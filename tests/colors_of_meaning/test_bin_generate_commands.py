import os
import shlex
import shutil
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
from colors_of_meaning.interface.cli.compass import CompassArgs
from colors_of_meaning.interface.cli.flag_resolution import ResolvedRun, resolve_flags
from colors_of_meaning.interface.cli.generate import GenerateArgs
from colors_of_meaning.interface.cli.grounding import GroundingArgs
from colors_of_meaning.interface.cli.main import COMMAND_LOADERS, load_command
from colors_of_meaning.interface.cli.rate_distortion import RateDistortionArgs
from colors_of_meaning.interface.cli.train import TrainArgs
from colors_of_meaning.shared.configuration import DEFAULT_MODEL_PATH
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
AGNEWS_MODEL_PATH = DEFAULT_MODEL_PATH
GENERATE_SCRIPT_PATH = REPOSITORY_ROOT / "bin" / "generate"
README_PATH = REPOSITORY_ROOT / "README.MD"
CLI_DOC_PATH = REPOSITORY_ROOT / "docs" / "cli.md"
TRACE_VARIABLE = "GENERATE_TRACE_FILE"
TRACE_PATH_FROM_SCRATCH = Path("caller-trace") / "calls"
ARGUMENT_TERMINATOR = "\0"
CALL_TERMINATOR = "\0\n"
PRINTED_COMMAND_PREFIX = "+ "
STUBBED_COMMANDS = ("tox", "mkdir", "curl", "cmp")
RECORDING_STUB = '#!/usr/bin/env bash\necho "$(basename "$0") $*" >> "$STUB_CALLS"\n'
QUALIFYING_PARAGRAPH = "The keeper climbed the lighthouse stair at dusk, trimmed the wick and watched the fog. " * 3
PARAGRAPHS_PER_BOOK = 3
CORPUS_BOOKS = ("first_author/first_work.txt", "second_author/second_work.txt")

EVERY_STAGE_OPTIONS = ("--with-book", "--retrain")
REFRESHED_AUTHORSHIP_OPTIONS = ("--only", "authorship", "--refresh-scaling", "--scaling-workers", "2")
REFRESHED_SCALING = (True, 2)
ONLY_EVAL_SUITE_OPTIONS = ("--only", "eval-suite")
ONLY_BOOK_OPTIONS = ("--only", "book", "--with-book")
ONLY_DOCUMENTS_RATE_DISTORTION_OPTIONS = ("--only", "documents-rate-distortion")
DEFAULT_DOCUMENTS_DIRECTORY = "documents"
DOCUMENTED_COMMAND_PREFIX = "tox -e "
SHELL_LINE_CONTINUATION = "\\\n"
DOCUMENTS_SOURCE = ["--source", "documents"]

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
DOCUMENTS_PROJECTOR = ("artifacts/models/projector_documents_valsel.pth", "supervised")
DOCUMENTS_TRAINING_PARAGRAPH_CAPS = (300, 300)

ToxCall = Tuple[str, List[str]]


def _args_type(tox_environment: str) -> Type[Any]:
    return load_command(tox_environment)[1]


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
    args_type = _args_type(tox_environment)
    flag_lists = [flags for environment, flags in dry_run.tox_calls if environment == tox_environment]
    parsed_calls = [tyro.cli(args_type, args=flags) for flags in flag_lists]
    return [
        resolve_flags(args, SynestheticConfig.from_yaml(str(REPOSITORY_ROOT / args.config))) for args in parsed_calls
    ]


def _resolved_rate_distortion_calls(dry_run: DryRun) -> List[ResolvedRun[RateDistortionArgs]]:
    return _resolved_calls(dry_run, "rate_distortion")


def _agnews_projector_reader_types(dry_run: DryRun) -> List[str]:
    return [_resolved_calls(dry_run, environment)[0].args.mapper_type for environment in AGNEWS_PROJECTOR_READERS]


def _parsed_trainings(dry_run: DryRun) -> List[TrainArgs]:
    return [tyro.cli(TrainArgs, args=flags) for environment, flags in dry_run.tox_calls if environment == "train"]


def _agnews_projector_training_type(dry_run: DryRun) -> str:
    trainings = _parsed_trainings(dry_run)
    return next(training.mapper_type for training in trainings if training.output_model == AGNEWS_MODEL_PATH)


def _parsed_documents_training(dry_run: DryRun) -> TrainArgs:
    return next(training for training in _parsed_trainings(dry_run) if training.source == "documents")


def _resolved_documents_training(dry_run: DryRun) -> ResolvedRun[TrainArgs]:
    return next(run for run in _resolved_calls(dry_run, "train") if run.args.source == "documents")


def _resolved_documents_rate_distortion(dry_run: DryRun) -> ResolvedRun[RateDistortionArgs]:
    return next(run for run in _resolved_rate_distortion_calls(dry_run) if run.args.source == "documents")


def _reads_the_documents_corpus(command: List[str]) -> bool:
    return any(command[index : index + len(DOCUMENTS_SOURCE)] == DOCUMENTS_SOURCE for index in range(len(command)))


def _documented_tox_commands(document_path: Path) -> List[List[str]]:
    joined_lines = document_path.read_text(encoding="utf-8").replace(SHELL_LINE_CONTINUATION, " ").splitlines()
    return [shlex.split(line, comments=True) for line in joined_lines if line.startswith(DOCUMENTED_COMMAND_PREFIX)]


def _is_documents_rate_distortion(command: List[str]) -> bool:
    return command[2:3] == ["rate_distortion"] and _reads_the_documents_corpus(command)


def _documented_documents_rate_distortion_commands(document_path: Path) -> List[List[str]]:
    commands = _documented_tox_commands(document_path)
    return [command for command in commands if _is_documents_rate_distortion(command)]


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


def _is_trace_or_anthropic_variable(name: str) -> bool:
    return name == TRACE_VARIABLE or name.startswith("ANTHROPIC_")


def _environment_without_trace_or_credentials() -> Dict[str, str]:
    return {name: value for name, value in os.environ.items() if not _is_trace_or_anthropic_variable(name)}


def _absolute_trace(scratch_directory: Path) -> Dict[str, str]:
    return {TRACE_VARIABLE: str(scratch_directory / TRACE_PATH_FROM_SCRATCH)}


def _corpus_options(documents_dir: Path) -> Tuple[str, ...]:
    return ("--documents-dir", str(documents_dir))


def _dry_run(
    scratch_directory: Path, generate_script: Path, options: Tuple[str, ...], trace_variables: Mapping[str, str]
) -> DryRun:
    stub_calls = scratch_directory / "stub-calls"
    (scratch_directory / TRACE_PATH_FROM_SCRATCH).parent.mkdir()
    environment = {
        **_environment_without_trace_or_credentials(),
        "PATH": f"{_stub_directory(scratch_directory)}{os.pathsep}{os.environ['PATH']}",
        "STUB_CALLS": str(stub_calls),
        **trace_variables,
    }
    checkout_before = _checkout_status()
    completed = subprocess.run(
        ["bash", str(generate_script), "--dry-run", *options],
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
    options = _corpus_options(documents_corpus) + EVERY_STAGE_OPTIONS
    return _dry_run(scratch_directory, GENERATE_SCRIPT_PATH, options, _absolute_trace(scratch_directory))


@pytest.fixture(scope="module")
def refreshed_authorship_dry_run(tmp_path_factory: pytest.TempPathFactory, documents_corpus: Path) -> DryRun:
    scratch_directory = tmp_path_factory.mktemp("refreshed_authorship")
    options = _corpus_options(documents_corpus) + EVERY_STAGE_OPTIONS + REFRESHED_AUTHORSHIP_OPTIONS
    return _dry_run(scratch_directory, GENERATE_SCRIPT_PATH, options, _absolute_trace(scratch_directory))


@pytest.fixture(scope="module")
def untraced_every_stage_dry_run(tmp_path_factory: pytest.TempPathFactory, documents_corpus: Path) -> DryRun:
    options = _corpus_options(documents_corpus) + EVERY_STAGE_OPTIONS
    return _dry_run(tmp_path_factory.mktemp("untraced_every_stage"), GENERATE_SCRIPT_PATH, options, {})


@pytest.fixture(scope="module")
def only_book_dry_run(tmp_path_factory: pytest.TempPathFactory) -> DryRun:
    scratch_directory = tmp_path_factory.mktemp("only_book")
    return _dry_run(scratch_directory, GENERATE_SCRIPT_PATH, ONLY_BOOK_OPTIONS, _absolute_trace(scratch_directory))


@pytest.fixture(scope="module")
def caller_relative_trace_dry_run(tmp_path_factory: pytest.TempPathFactory, documents_corpus: Path) -> DryRun:
    trace_variables = {TRACE_VARIABLE: str(TRACE_PATH_FROM_SCRATCH)}
    scratch_directory = tmp_path_factory.mktemp("caller_relative_trace")
    options = _corpus_options(documents_corpus) + ONLY_EVAL_SUITE_OPTIONS
    return _dry_run(scratch_directory, GENERATE_SCRIPT_PATH, options, trace_variables)


@pytest.fixture(scope="module")
def default_corpus_documents_rate_distortion_dry_run(tmp_path_factory: pytest.TempPathFactory) -> DryRun:
    checkout_copy = tmp_path_factory.mktemp("checkout_copy")
    copied_script = checkout_copy / GENERATE_SCRIPT_PATH.relative_to(REPOSITORY_ROOT)
    copied_script.parent.mkdir()
    shutil.copy(GENERATE_SCRIPT_PATH, copied_script)
    (checkout_copy / DEFAULT_DOCUMENTS_DIRECTORY).mkdir()
    return _dry_run(
        checkout_copy, copied_script, ONLY_DOCUMENTS_RATE_DISTORTION_OPTIONS, _absolute_trace(checkout_copy)
    )


class TestBinGenerateCommands:
    def test_should_train_the_agnews_projector_as_the_supervised_type_when_every_stage_retrains(
        self, every_stage_dry_run: DryRun
    ) -> None:
        assert _agnews_projector_training_type(every_stage_dry_run) == AGNEWS_PROJECTOR_TYPE

    def test_should_load_the_agnews_projector_as_its_trained_type_when_a_report_stage_reads_it(
        self, every_stage_dry_run: DryRun
    ) -> None:
        assert _agnews_projector_reader_types(every_stage_dry_run) == AGNEWS_PROJECTOR_READER_TYPES

    def test_should_leave_the_paragraph_cap_to_the_config_when_every_stage_retrains_the_documents_projector(
        self, every_stage_dry_run: DryRun
    ) -> None:
        assert _parsed_documents_training(every_stage_dry_run).paragraphs_per_work is None

    def test_should_resolve_the_documents_config_cap_of_300_paragraphs_when_reading_the_documents_training_call(
        self, every_stage_dry_run: DryRun
    ) -> None:
        run = _resolved_documents_training(every_stage_dry_run)
        caps = (run.config.dataset.paragraphs_per_work, run.args.paragraphs_per_work)
        assert caps == DOCUMENTS_TRAINING_PARAGRAPH_CAPS

    def test_should_write_the_documents_projector_as_the_supervised_type_when_every_stage_retrains(
        self, every_stage_dry_run: DryRun
    ) -> None:
        training = _parsed_documents_training(every_stage_dry_run)
        assert (training.output_model, training.mapper_type) == DOCUMENTS_PROJECTOR

    def test_should_measure_the_documents_projector_as_its_trained_type_when_reading_the_documents_rate_distortion_call(
        self, every_stage_dry_run: DryRun
    ) -> None:
        args = _resolved_documents_rate_distortion(every_stage_dry_run).args
        assert (args.model_path, args.mapper_type) == DOCUMENTS_PROJECTOR

    def test_should_show_the_command_bin_generate_runs_when_the_readme_documents_the_documents_rate_distortion_run(
        self, default_corpus_documents_rate_distortion_dry_run: DryRun
    ) -> None:
        documented = _documented_documents_rate_distortion_commands(README_PATH)
        assert documented == default_corpus_documents_rate_distortion_dry_run.recorded_calls

    def test_should_show_the_command_bin_generate_runs_when_the_cli_doc_documents_the_documents_rate_distortion_run(
        self, default_corpus_documents_rate_distortion_dry_run: DryRun
    ) -> None:
        documented = _documented_documents_rate_distortion_commands(CLI_DOC_PATH)
        assert documented == default_corpus_documents_rate_distortion_dry_run.recorded_calls

    def test_should_record_one_call_per_retrained_projector_report_stage_lossless_step_and_book_when_every_stage_runs(
        self, every_stage_dry_run: DryRun
    ) -> None:
        assert len(every_stage_dry_run.tox_calls) == EVERY_STAGE_TOX_CALLS

    @pytest.mark.parametrize("call_index", range(EVERY_STAGE_TOX_CALLS))
    def test_should_parse_with_its_environments_args_when_reading_a_call_every_stage_records(
        self, every_stage_dry_run: DryRun, call_index: int
    ) -> None:
        environment, flags = every_stage_dry_run.tox_calls[call_index]
        args_type = _args_type(environment)
        assert isinstance(tyro.cli(args_type, args=flags), args_type)

    def test_should_name_a_dispatcher_command_with_every_environment_when_every_stage_records_its_calls(
        self, every_stage_dry_run: DryRun
    ) -> None:
        environments = {environment for environment, _ in every_stage_dry_run.tox_calls}
        assert environments <= set(COMMAND_LOADERS)

    def test_should_record_the_book_call_without_any_anthropic_variable_when_only_the_book_is_asked_for(
        self, only_book_dry_run: DryRun
    ) -> None:
        environments = [environment for environment, _ in only_book_dry_run.tox_calls]
        assert environments == ["generate"]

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
