import os
import re
import subprocess
from dataclasses import fields
from pathlib import Path
from typing import Any, get_args, get_type_hints

import pytest
import yaml  # type: ignore
from assertpy import assert_that

from colors_of_meaning.infrastructure.dataset.dataset_registry import DocumentCorpusOptions
from colors_of_meaning.interface.api.correlation_id_middleware import CORRELATION_HEADER
from colors_of_meaning.interface.cli.flag_resolution import (
    FROM_CONFIG_HELP,
    WholeSplitSpelling,
    config_paths,
    flag_name,
)
from colors_of_meaning.interface.cli.main import COMMAND_LOADERS, load_command
from colors_of_meaning.shared.synesthetic_config import DistanceMetric

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
README_PATH = REPOSITORY_ROOT / "README.MD"
DESIGN_DOC_PATH = REPOSITORY_ROOT / "docs" / "design.md"
CLI_DOC_PATH = REPOSITORY_ROOT / "docs" / "cli.md"
TOX_CONFIGURATION_PATH = REPOSITORY_ROOT / "tox.ini"
SERVICE_TEMPLATE_PATH = REPOSITORY_ROOT / "infrastructure" / "packer" / "service.pkr.hcl"
SERVICE_WORKFLOW_PATH = REPOSITORY_ROOT / ".github" / "workflows" / "service.yml"
CREATE_LATEST_SCRIPT_PATH = REPOSITORY_ROOT / "create-latest.sh"
CONTRIBUTING_PATH = REPOSITORY_ROOT / "CONTRIBUTING.rst"
CHANGELOG_PATH = REPOSITORY_ROOT / "CHANGELOG.rst"
CONTRIBUTING_REQUIRED_PHRASES = (
    "``gate``",
    "bin/github-settings apply",
    "bin/github-settings check",
    "disabled",
    "git tag -a vX.Y.Z -m vX.Y.Z origin/main",
    "git push origin vX.Y.Z",
    "CI never applies them",
    "Build Service** run of the ``main`` commit",
    "Docker token",
    "patch release",
    "until the next merge",
)
CONTRIBUTING_RETIRED_PHRASES = ("``pr-gate``", "git push upstream", "--repository pypi")
CHANGELOG_RETIRED_PHRASE = "Initial project structure"


def _read_readme() -> str:
    return README_PATH.read_text(encoding="utf-8")


def _read_design_doc() -> str:
    return DESIGN_DOC_PATH.read_text(encoding="utf-8")


def _read_cli_doc() -> str:
    return CLI_DOC_PATH.read_text(encoding="utf-8")


SERVICE_IMAGE_HEADING = "### Service image"


def _readme_service_image_section() -> str:
    after_heading = _read_readme().partition(SERVICE_IMAGE_HEADING)[2]
    return after_heading.partition("\n#")[0]


UNIMPLEMENTED_INFRASTRUCTURE_TERMS = (
    "Redis",
    "Vault",
    "Pub/Sub",
    "circuit breaker",
    "distributed tracing",
    "Terraform",
)


def _unimplemented_infrastructure_terms_in(document: str) -> list[str]:
    lowered = document.lower()
    return [term for term in UNIMPLEMENTED_INFRASTRUCTURE_TERMS if term.lower() in lowered]


RETIRED_AUTHENTICATION_TERMS = (
    "APP_ADMIN",
    "Argon2",
    "basic-auth",
    "hash_password",
)


def _retired_authentication_terms_in(document: str) -> list[str]:
    lowered = document.lower()
    return [term for term in RETIRED_AUTHENTICATION_TERMS if term.lower() in lowered]


RETIRED_DISTANCE_PROXY_TERMS = (
    "sliced",
    "fidelity gate",
    "fidelity-gated",
    "--fidelity-",
    "DistanceFidelity",
    "distance fidelity",
    "~92 ms",
    "~200×",
)


def _retired_distance_proxy_terms_in(document: str) -> list[str]:
    lowered = document.lower()
    return [term for term in RETIRED_DISTANCE_PROXY_TERMS if term.lower() in lowered]


RETIRED_COMPRESSION_CLAIMS = (
    "rather than by cosine similarity",
    "less per token",
    "12 bits per sentence costs",
    "full-lexical",
)


def _normalised(document: str) -> str:
    return " ".join(document.split())


def _retired_compression_claims_in(document: str) -> list[str]:
    normalised = _normalised(document)
    return [claim for claim in RETIRED_COMPRESSION_CLAIMS if claim in normalised]


RETIRED_DISTANCE_FLAGS = ("--metric exact", "--metrics")
RETIRED_PROJECTOR_AND_CODEBOOK_FLAGS = ("--mapper ", "--codebook-path")


def _retired_flags_in(document: str, retired_flags: tuple[str, ...]) -> list[str]:
    normalised = _normalised(document)
    return [flag for flag in retired_flags if flag in normalised]


def _retired_distance_flags_in(document: str) -> list[str]:
    return _retired_flags_in(document, RETIRED_DISTANCE_FLAGS)


def _retired_projector_and_codebook_flags_in(document: str) -> list[str]:
    return _retired_flags_in(document, RETIRED_PROJECTOR_AND_CODEBOOK_FLAGS)


def _documents_under_docs() -> list[Path]:
    return sorted((REPOSITORY_ROOT / "docs").rglob("*.md"))


RETIRED_CONTRACT_TESTING_CLAIM = "consumer-driven"


def _mentions_consumer_driven_contracts(document: str) -> bool:
    return RETIRED_CONTRACT_TESTING_CLAIM in _normalised(document).lower()


STATUS_EMOJI = ("✅", "◑", "➕", "⬜", "✓", "\U0001f4c2", "\U0001f4c4")
NON_COMMAND_ENVIRONMENTS = frozenset({"format", "watch", "clean", "build", "publish"})
ENVIRONMENT_HEADER_PREFIX = "[testenv:"


RETIRED_AXIS_CLAIMS = (
    "validated",
    "hue↔topic nmi",
    "brysbaert concreteness lexicon",
    "hue tracks topic",
    "chroma tracks concreteness",
    "negative control",
    "reported as a falsification",
)


def _retired_axis_claims_in(document: str) -> list[str]:
    normalised = _normalised(document).lower()
    return [claim for claim in RETIRED_AXIS_CLAIMS if claim in normalised]


def _status_emoji_in(document: str) -> list[str]:
    return [glyph for glyph in STATUS_EMOJI if glyph in document]


def _environment_headers() -> list[str]:
    lines = TOX_CONFIGURATION_PATH.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.startswith(ENVIRONMENT_HEADER_PREFIX)]


def _environment_name(header: str) -> str:
    return header[len(ENVIRONMENT_HEADER_PREFIX) : -1]


def _command_environment_names() -> list[str]:
    names = [_environment_name(header) for header in _environment_headers()]
    return [name for name in names if name not in NON_COMMAND_ENVIRONMENTS]


def _undocumented_command_environments() -> list[str]:
    cli_doc = _read_cli_doc()
    return [name for name in _command_environment_names() if f"`{name}`" not in cli_doc]


PLATFORM_ASSIGNMENT = re.compile(r'^\s*platform\s*=\s*"([^"]+)"', re.MULTILINE)
TAGS_ASSIGNMENT = re.compile(r"^\s*tags\s*=\s*\[([^\]]*)\]", re.MULTILINE)
QUOTED_VALUE = re.compile(r'"([^"]*)"')
PER_ARCHITECTURE_SERVICE_TAG = "${var.version}-${source.name}"
ARM64_BUILD_CONFIGURATION = {"runner": "ubuntu-24.04-arm", "platform": "arm64"}
MATRIX_RUNNER = "${{ matrix.configuration.runner }}"
SERIALISED_SERVICE_RUNS = {
    "group": "build-service-${{ github.ref }}-${{ github.event_name }}-${{ github.run_attempt }}",
    "cancel-in-progress": False,
}
PUBLISHING_JOBS = ("service-manifests", "release")
MOVING_TAGS = ("latest", "main")
RETIRED_SERVICE_IMAGE_CLAIM = "publishes `<version>` and `latest`"
LATEST_IS_THE_NEWEST_RELEASE = "`latest` is always the newest release"
BUILDER_REPOSITORY = "svanosselaer/colors-of-meaning-builder"
SERVICE_REPOSITORY = "svanosselaer/colors-of-meaning-service"
RECORDING_DOCKER = '#!/usr/bin/env bash\necho "$*" >> "$DOCKER_CALLS"\n[ "$*" != "$DOCKER_FAILS_ON" ]\n'


def _read_service_template() -> str:
    return SERVICE_TEMPLATE_PATH.read_text(encoding="utf-8")


def _service_template_platforms() -> list[str]:
    return PLATFORM_ASSIGNMENT.findall(_read_service_template())


def _service_template_tags() -> list[str]:
    tag_lists = TAGS_ASSIGNMENT.findall(_read_service_template())
    return [tag for tag_list in tag_lists for tag in QUOTED_VALUE.findall(tag_list)]


def _read_service_workflow() -> dict[str, Any]:
    return yaml.safe_load(SERVICE_WORKFLOW_PATH.read_text(encoding="utf-8"))


def _service_workflow_job(name: str) -> dict[str, Any]:
    return _read_service_workflow()["jobs"][name]


def _service_build_configurations() -> list[dict[str, str]]:
    return _service_workflow_job("build").get("strategy", {}).get("matrix", {}).get("configuration", [])


def _run_create_latest(
    scratch_directory: Path, arguments: tuple[str, ...], failing_call: str = ""
) -> tuple[int, list[str]]:
    shim_directory = scratch_directory / "shims"
    shim_directory.mkdir()
    recording_docker = shim_directory / "docker"
    recording_docker.write_text(RECORDING_DOCKER, encoding="utf-8")
    recording_docker.chmod(0o755)
    (scratch_directory / "docker-config").mkdir()
    calls_path = scratch_directory / "docker-calls"
    environment = {
        **os.environ,
        "PATH": f"{shim_directory}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_CONFIG": str(scratch_directory / "docker-config"),
        "DOCKER_CALLS": str(calls_path),
        "DOCKER_FAILS_ON": failing_call,
    }
    completed = subprocess.run(
        ["bash", str(CREATE_LATEST_SCRIPT_PATH), *arguments], env=environment, check=False, capture_output=True
    )
    calls = calls_path.read_text(encoding="utf-8").splitlines() if calls_path.exists() else []
    return completed.returncode, calls


def _create_latest_exit_status(
    scratch_directory: Path, arguments: tuple[str, ...], failing_call: str = ""
) -> tuple[int, bool]:
    exit_status, calls = _run_create_latest(scratch_directory, arguments, failing_call)
    return exit_status, bool(calls)


def _docker_calls_of_create_latest(scratch_directory: Path, *arguments: str, failing_call: str = "") -> list[str]:
    return _run_create_latest(scratch_directory, arguments, failing_call)[1]


def _calls_naming(calls: list[str], tag: str) -> list[str]:
    return [call for call in calls if call.endswith(f":{tag}") or f":{tag} " in call]


def _manifest_calls(calls: list[str], verb: str) -> list[str]:
    return [call for call in calls if call.startswith(f"manifest {verb} ")]


def _manifest_creation(repository: str, tag: str, architecture_tag_prefix: str) -> str:
    return (
        f"manifest create {repository}:{tag} --amend {repository}:{architecture_tag_prefix}amd64"
        f" --amend {repository}:{architecture_tag_prefix}arm64"
    )


CONFIG_BACKED_FLAGS_HEADING = "### Config-backed flags"
UNBACKED_FLAGS_HEADING = "### Flags the config does not set"
CORPUS_FLAGS_HEADING = "### Authored-corpus flags"
DISTANCES_HEADING = "## Distances"
DEFAULT_CONFIGS_HEADING = "### Default configs"
CONFIG_FIELD = "config"
BACKTICKED = re.compile(r"`([^`]+)`")
TABLE_HEADER_ROWS = 2
FLAG_PREFIX = "--"
CORPUS_SOURCE_FLAG = "--source"
PLAIN_FLAG = "plain"
CONFIG_BACKED_FLAG = "config-backed"
UNDECLARED_FLAG = "undeclared"
RETIRED_RETRIEVAL_SKIP_CLAIM = "is skipped, with a reason, under `--task retrieval`"
CLI_SOURCE_DIRECTORY = REPOSITORY_ROOT / "src" / "colors_of_meaning" / "interface" / "cli"
PACKAGE_MARKER_STEM = "__init__"
FILL_ONLY_MARK = "fill-only"
SAMPLE_CAP_MARK = "(a sample cap)"

ConfigBindingClaim = tuple[str, str, str, bool, bool]


def _cli_doc_section(heading: str) -> str:
    after_heading = _read_cli_doc().partition(f"\n{heading}\n")[2]
    return after_heading.partition("\n#")[0]


def _raw_cells(row: str) -> list[str]:
    return row.strip().strip("|").split("|")


def _backticked_cells(row: str) -> list[list[str]]:
    return [BACKTICKED.findall(cell) for cell in _raw_cells(row)]


def _table_lines(section: str) -> list[str]:
    rows = [line for line in section.splitlines() if line.startswith("|")]
    return rows[TABLE_HEADER_ROWS:]


def _table_rows(section: str) -> list[list[list[str]]]:
    return [_backticked_cells(row) for row in _table_lines(section)]


def _flags_in(tokens: list[str]) -> list[str]:
    return [token for token in tokens if token.startswith(FLAG_PREFIX)]


def _command_args_types() -> dict[str, type]:
    return {command: load_command(command)[1] for command in COMMAND_LOADERS}


def _declared_flags(args_type: type) -> set[str]:
    return {flag_name(args_field.name) for args_field in fields(args_type)}


def _documented_default_configs() -> dict[str, str]:
    rows = _table_rows(_cli_doc_section(DEFAULT_CONFIGS_HEADING))
    return {command: paths[0] for paths, commands in rows for command in commands}


def _default_config(args_type: type) -> object:
    return {args_field.name: args_field.default for args_field in fields(args_type)}.get(CONFIG_FIELD)


def _declared_default_configs() -> dict[str, object]:
    defaults = {command: _default_config(args_type) for command, args_type in _command_args_types().items()}
    return {command: default for command, default in defaults.items() if default is not None}


def _documented_row_bindings(row: str) -> list[ConfigBindingClaim]:
    flag_cell, field_cell, _ = _raw_cells(row)
    flags, paths, commands = _backticked_cells(row)
    is_fill_only = FILL_ONLY_MARK in field_cell
    is_sample_cap = SAMPLE_CAP_MARK in flag_cell
    return [(command, _flags_in(flags)[0], paths[0], is_fill_only, is_sample_cap) for command in commands]


def _documented_config_bindings() -> list[ConfigBindingClaim]:
    rows = _table_lines(_cli_doc_section(CONFIG_BACKED_FLAGS_HEADING))
    return sorted(binding for row in rows for binding in _documented_row_bindings(row))


def _takes_whole_split_spelling(args_type: type, field_name: str) -> bool:
    metadata = get_type_hints(args_type, include_extras=True)[field_name].__metadata__
    return any(isinstance(entry, WholeSplitSpelling) for entry in metadata)


def _declared_config_bindings() -> list[ConfigBindingClaim]:
    return sorted(
        (
            command,
            flag_name(field_name),
            marker.path,
            marker.fill_only,
            _takes_whole_split_spelling(args_type, field_name),
        )
        for command, args_type in _command_args_types().items()
        for field_name, marker in config_paths(args_type).items()
    )


def _flag_status(args_type: type, flag: str) -> str:
    if flag not in _declared_flags(args_type):
        return UNDECLARED_FLAG
    backed_flags = {flag_name(field_name) for field_name in config_paths(args_type)}
    return CONFIG_BACKED_FLAG if flag in backed_flags else PLAIN_FLAG


def _documented_unbacked_flag_statuses() -> set[str]:
    args_types = _command_args_types()
    rows = _table_rows(_cli_doc_section(UNBACKED_FLAGS_HEADING))
    return {
        _flag_status(args_types[command], flag)
        for flags, commands, _ in rows
        for flag in _flags_in(flags)
        for command in commands
    }


def _documented_corpus_flag_commands() -> dict[frozenset[str], set[str]]:
    rows = _table_rows(_cli_doc_section(CORPUS_FLAGS_HEADING))
    return {frozenset(_flags_in(flags)): set(commands) for flags, commands in rows}


def _corpus_option_flags() -> frozenset[str]:
    return frozenset(flag_name(option.name) for option in fields(DocumentCorpusOptions))


def _commands_declaring(flags: frozenset[str]) -> set[str]:
    return {command for command, args_type in _command_args_types().items() if flags <= _declared_flags(args_type)}


def _declared_corpus_flag_commands() -> dict[frozenset[str], set[str]]:
    corpus_flag_groups = (frozenset({CORPUS_SOURCE_FLAG}), _corpus_option_flags())
    return {flags: _commands_declaring(flags) for flags in corpus_flag_groups}


def _documented_distance_names() -> list[str]:
    return [names[0] for names, *_ in _table_rows(_cli_doc_section(DISTANCES_HEADING))]


def _cli_helper_module_stems() -> list[str]:
    stems = sorted(path.stem for path in CLI_SOURCE_DIRECTORY.glob("*.py"))
    return [stem for stem in stems if stem not in COMMAND_LOADERS and stem != PACKAGE_MARKER_STEM]


def _cli_helper_modules_missing_from_design_doc() -> list[str]:
    design_doc = _read_design_doc()
    return [stem for stem in _cli_helper_module_stems() if f"interface/cli/{stem}" not in design_doc]


class TestReadmeClaimsConsistency:
    def test_should_not_cite_the_stale_73_book_count_when_reading_readme(self) -> None:
        assert_that(_read_readme()).does_not_contain("73 book")

    def test_should_state_the_committed_133_work_count_when_reading_readme(self) -> None:
        assert_that(_read_readme()).contains("133 works")

    def test_should_not_blame_the_bit_budget_for_the_jensen_shannon_peak_when_reading_readme(self) -> None:
        assert_that(_read_readme()).does_not_contain("past 9 bits the extra")

    def test_should_cite_the_structure_objective_report_when_reading_readme(self) -> None:
        assert_that(_read_readme()).contains("reports/structure_objective.md")


class TestDesignDocClaimsConsistency:
    def test_should_not_label_the_distance_wasserstein_2_when_reading_design_doc(self) -> None:
        assert_that(_read_design_doc()).does_not_contain("Wasserstein-2")

    def test_should_label_the_distance_wasserstein_1_when_reading_design_doc(self) -> None:
        assert_that(_read_design_doc()).contains("Wasserstein-1")

    def test_should_not_describe_training_as_random_targets_when_reading_design_doc(self) -> None:
        assert_that(_read_design_doc()).does_not_contain("random targets")

    def test_should_not_blame_the_bit_budget_for_the_jensen_shannon_peak_when_reading_design_doc(self) -> None:
        assert_that(_read_design_doc()).does_not_contain("12 bits buys perceptual fidelity")

    def test_should_cite_the_structure_objective_report_when_reading_design_doc(self) -> None:
        assert_that(_read_design_doc()).contains("reports/structure_objective.md")


class TestReadmeDoesNotOverclaimInfrastructure:
    def test_should_not_advertise_unimplemented_infrastructure_when_reading_readme(self) -> None:
        assert_that(_unimplemented_infrastructure_terms_in(_read_readme())).is_empty()


class TestDocsDoNotClaimRetiredAuthentication:
    def test_should_not_describe_api_authentication_when_reading_readme(self) -> None:
        assert_that(_retired_authentication_terms_in(_read_readme())).is_empty()

    def test_should_not_describe_api_authentication_when_reading_cli_doc(self) -> None:
        assert_that(_retired_authentication_terms_in(_read_cli_doc())).is_empty()

    def test_should_not_describe_api_authentication_when_reading_design_doc(self) -> None:
        assert_that(_retired_authentication_terms_in(_read_design_doc())).is_empty()


class TestDocsDoNotDescribeRetiredDistanceProxy:
    def test_should_not_describe_the_retired_distance_proxy_when_reading_readme(self) -> None:
        assert_that(_retired_distance_proxy_terms_in(_read_readme())).is_empty()

    def test_should_not_describe_the_retired_distance_proxy_when_reading_cli_doc(self) -> None:
        assert_that(_retired_distance_proxy_terms_in(_read_cli_doc())).is_empty()

    def test_should_not_describe_the_retired_distance_proxy_when_reading_design_doc(self) -> None:
        assert_that(_retired_distance_proxy_terms_in(_read_design_doc())).is_empty()


class TestDocsDoNotNameRetiredDistanceFlags:
    def test_should_not_name_the_retired_distance_flags_when_reading_readme(self) -> None:
        assert_that(_retired_distance_flags_in(_read_readme())).is_empty()

    @pytest.mark.parametrize("document_path", _documents_under_docs(), ids=lambda path: path.name)
    def test_should_not_name_the_retired_distance_flags_when_reading_a_document_under_docs(
        self, document_path: Path
    ) -> None:
        assert_that(_retired_distance_flags_in(document_path.read_text(encoding="utf-8"))).is_empty()

    def test_should_scan_the_cli_doc_when_listing_the_documents_under_docs(self) -> None:
        assert_that(_documents_under_docs()).contains(CLI_DOC_PATH)

    def test_should_find_both_retired_flags_when_a_document_names_them_across_a_line_break(self) -> None:
        planted = "tox -e compass -- --mapper plain --metric\n  exact\ntox -e ablate -- --metrics cosine"

        assert_that(_retired_distance_flags_in(planted)).is_equal_to(["--metric exact", "--metrics"])


class TestDocsDoNotNameRetiredProjectorAndCodebookFlags:
    def test_should_not_name_the_retired_projector_and_codebook_flags_when_reading_readme(self) -> None:
        assert_that(_retired_projector_and_codebook_flags_in(_read_readme())).is_empty()

    @pytest.mark.parametrize("document_path", _documents_under_docs(), ids=lambda path: path.name)
    def test_should_not_name_the_retired_projector_and_codebook_flags_when_reading_a_document_under_docs(
        self, document_path: Path
    ) -> None:
        assert_that(_retired_projector_and_codebook_flags_in(document_path.read_text(encoding="utf-8"))).is_empty()

    def test_should_find_both_retired_flags_when_a_document_names_them_across_a_line_break(self) -> None:
        planted = "tox -e compass -- --mapper\n  plain\ntox -e eval -- --codebook-path codebook_64"

        assert_that(_retired_projector_and_codebook_flags_in(planted)).is_equal_to(["--mapper ", "--codebook-path"])

    def test_should_not_flag_the_mapper_type_flag_when_a_document_names_it(self) -> None:
        planted = "tox -e grounding -- --mapper-type supervised --codebook-name codebook_4096"

        assert_that(_retired_projector_and_codebook_flags_in(planted)).is_empty()


EVALUATION_TIE_RULE = "distance tie goes to the earlier training document"
RETIRED_SHORTLIST_PHRASES = ["shortlist", "re-rank", "approximate hnsw", "ties keep their cosine order"]
RANKING_DOCUMENTS = {"readme": _read_readme, "design_doc": _read_design_doc, "cli_doc": _read_cli_doc}


class TestDocsDiscloseTheEvaluationRanking:
    def test_should_not_repeat_the_retired_compression_claims_when_reading_readme(self) -> None:
        assert_that(_retired_compression_claims_in(_read_readme())).is_empty()

    def test_should_not_claim_matched_bit_budgets_when_reading_design_doc(self) -> None:
        assert_that(_normalised(_read_design_doc())).does_not_contain("matched bit budgets")

    @pytest.mark.parametrize("document", RANKING_DOCUMENTS, ids=list(RANKING_DOCUMENTS))
    def test_should_state_the_tie_rule_of_the_exact_ranking_when_reading_each_document(self, document: str) -> None:
        assert_that(_normalised(RANKING_DOCUMENTS[document]())).contains(EVALUATION_TIE_RULE)

    @pytest.mark.parametrize("document", RANKING_DOCUMENTS, ids=list(RANKING_DOCUMENTS))
    @pytest.mark.parametrize("retired_phrase", RETIRED_SHORTLIST_PHRASES)
    def test_should_not_describe_the_retired_cosine_shortlist_when_reading_each_document(
        self, document: str, retired_phrase: str
    ) -> None:
        assert_that(_normalised(RANKING_DOCUMENTS[document]()).lower()).does_not_contain(retired_phrase)


RETIRED_GENERATION_CLAIMS = [
    "pay only for the delta",
    "only pay for the delta",
    "caching the summary-and-outline context",
]
GENERATION_DOCUMENTS = {"readme": _read_readme, "design_doc": _read_design_doc, "cli_doc": _read_cli_doc}


class TestDocsDescribeWhatBookGenerationCaches:
    @pytest.mark.parametrize("document", GENERATION_DOCUMENTS, ids=list(GENERATION_DOCUMENTS))
    @pytest.mark.parametrize("retired_claim", RETIRED_GENERATION_CLAIMS)
    def test_should_not_repeat_the_retired_caching_claims_when_reading_each_document(
        self, document: str, retired_claim: str
    ) -> None:
        assert_that(_normalised(GENERATION_DOCUMENTS[document]()).lower()).does_not_contain(retired_claim)


class TestDocsStateWhatEachColorAxisCarries:
    def test_should_not_repeat_the_retired_axis_claims_when_reading_readme(self) -> None:
        assert_that(_retired_axis_claims_in(_read_readme())).is_empty()

    def test_should_not_repeat_the_retired_axis_claims_when_reading_design_doc(self) -> None:
        assert_that(_retired_axis_claims_in(_read_design_doc())).is_empty()

    def test_should_not_repeat_the_retired_axis_claims_when_reading_cli_doc(self) -> None:
        assert_that(_retired_axis_claims_in(_read_cli_doc())).is_empty()

    def test_should_name_the_glasgow_norms_when_reading_readme(self) -> None:
        assert_that(_normalised(_read_readme())).contains("Glasgow")

    def test_should_name_the_glasgow_norms_when_reading_design_doc(self) -> None:
        assert_that(_normalised(_read_design_doc())).contains("Glasgow")


class TestReadmeStaysSuccinct:
    def test_should_not_use_status_emoji_when_reading_readme(self) -> None:
        assert_that(_status_emoji_in(_read_readme())).is_empty()


class TestCommandReferenceCoversEveryEnvironment:
    def test_should_document_every_command_environment_when_reading_cli_doc(self) -> None:
        assert_that(_undocumented_command_environments()).is_empty()


class TestReadmeDescribesServiceImage:
    def test_should_document_liveness_probe_when_reading_service_image_section(self) -> None:
        assert_that(_readme_service_image_section()).contains("/health/live")

    def test_should_document_smoke_script_when_reading_service_image_section(self) -> None:
        assert_that(_readme_service_image_section()).contains("./bin/smoke-service")

    def test_should_say_latest_is_the_newest_release_when_reading_service_image_section(self) -> None:
        assert_that(_readme_service_image_section()).contains(LATEST_IS_THE_NEWEST_RELEASE)

    def test_should_not_say_every_main_build_moves_latest_when_reading_service_image_section(self) -> None:
        assert_that(_readme_service_image_section()).does_not_contain(RETIRED_SERVICE_IMAGE_CLAIM)


class TestServiceTemplateBuildsEachArchitecture:
    def test_should_declare_amd64_and_arm64_platforms_when_reading_service_template(self) -> None:
        assert_that(_service_template_platforms()).contains("linux/amd64", "linux/arm64/v8")

    def test_should_tag_only_the_version_and_architecture_when_reading_service_template(self) -> None:
        assert_that(_service_template_tags()).is_equal_to([PER_ARCHITECTURE_SERVICE_TAG])


class TestServiceWorkflowPublishesMultiArchManifests:
    def test_should_pair_arm64_with_the_arm_runner_when_reading_service_build_matrix(self) -> None:
        assert_that(_service_build_configurations()).contains(ARM64_BUILD_CONFIGURATION)

    def test_should_run_the_build_on_the_matrix_runner_when_reading_service_workflow(self) -> None:
        assert_that(_service_workflow_job("build").get("runs-on")).is_equal_to(MATRIX_RUNNER)

    def test_should_serialise_runs_per_ref_without_cancelling_a_running_build_when_reading_service_workflow(
        self,
    ) -> None:
        assert_that(_read_service_workflow().get("concurrency")).is_equal_to(SERIALISED_SERVICE_RUNS)

    @pytest.mark.parametrize("job_name", PUBLISHING_JOBS)
    def test_should_fail_the_run_when_a_publishing_job_fails(self, job_name: str) -> None:
        assert_that(_service_workflow_job(job_name).get("continue-on-error", False)).is_false()

    def test_should_let_each_architecture_finish_when_the_other_fails(self) -> None:
        assert_that(_service_workflow_job("build").get("strategy", {}).get("fail-fast")).is_same_as(False)


class TestCreateLatestKeepsTheArchitectureTags:
    def test_should_build_latest_from_the_architecture_tags_when_create_latest_runs_without_a_version(
        self, tmp_path: Path
    ) -> None:
        calls = _docker_calls_of_create_latest(tmp_path, "builder")

        assert_that(_manifest_calls(calls, "create")).is_equal_to(
            [_manifest_creation(BUILDER_REPOSITORY, "latest", "")]
        )

    @pytest.mark.parametrize("moving_tag", MOVING_TAGS)
    def test_should_build_the_version_and_the_moving_tag_from_its_architecture_tags_when_create_latest_runs_with_both(
        self, tmp_path: Path, moving_tag: str
    ) -> None:
        calls = _docker_calls_of_create_latest(tmp_path, "service", "1.2.3", moving_tag)

        assert_that(_manifest_calls(calls, "create")).is_equal_to(
            [
                _manifest_creation(SERVICE_REPOSITORY, "1.2.3", "1.2.3-"),
                _manifest_creation(SERVICE_REPOSITORY, moving_tag, "1.2.3-"),
            ]
        )

    @pytest.mark.parametrize("moving_tag", MOVING_TAGS)
    def test_should_push_the_version_before_the_moving_tag_when_create_latest_runs_with_both(
        self, tmp_path: Path, moving_tag: str
    ) -> None:
        calls = _docker_calls_of_create_latest(tmp_path, "service", "1.2.3", moving_tag)

        assert_that(_manifest_calls(calls, "push")).is_equal_to(
            [f"manifest push {SERVICE_REPOSITORY}:1.2.3", f"manifest push {SERVICE_REPOSITORY}:{moving_tag}"]
        )

    @pytest.mark.parametrize("arguments", [("service", "1.2.3"), ("service", "1.2.3", "")])
    def test_should_publish_only_the_version_when_create_latest_runs_without_a_moving_tag(
        self, tmp_path: Path, arguments: tuple[str, ...]
    ) -> None:
        calls = _docker_calls_of_create_latest(tmp_path, *arguments)

        assert_that(_manifest_calls(calls, "push")).is_equal_to([f"manifest push {SERVICE_REPOSITORY}:1.2.3"])

    def test_should_exit_zero_when_create_latest_runs_without_a_version(self, tmp_path: Path) -> None:
        assert_that(_create_latest_exit_status(tmp_path, ("builder",))).is_equal_to((0, True))

    def test_should_exit_zero_when_create_latest_publishes_both_lists(self, tmp_path: Path) -> None:
        assert_that(_create_latest_exit_status(tmp_path, ("service", "1.2.3", "latest"))).is_equal_to((0, True))

    def test_should_exit_non_zero_when_pushing_the_version_fails(self, tmp_path: Path) -> None:
        failing_push = f"manifest push {SERVICE_REPOSITORY}:1.2.3"

        exit_status, recorded = _create_latest_exit_status(tmp_path, ("service", "1.2.3", "latest"), failing_push)

        assert_that((exit_status != 0, recorded)).is_equal_to((True, True))

    def test_should_leave_the_moving_tag_untouched_when_pushing_the_version_fails(self, tmp_path: Path) -> None:
        failing_push = f"manifest push {SERVICE_REPOSITORY}:1.2.3"

        calls = _docker_calls_of_create_latest(tmp_path, "service", "1.2.3", "latest", failing_call=failing_push)

        assert_that((bool(calls), _calls_naming(calls, "latest"))).is_equal_to((True, []))

    def test_should_exit_non_zero_when_creating_the_moving_tag_fails(self, tmp_path: Path) -> None:
        failing_creation = _manifest_creation(SERVICE_REPOSITORY, "latest", "1.2.3-")

        exit_status, recorded = _create_latest_exit_status(tmp_path, ("service", "1.2.3", "latest"), failing_creation)

        assert_that((exit_status != 0, recorded)).is_equal_to((True, True))


class TestDocsDescribeTheContractTestsThatExist:
    def test_should_not_claim_consumer_driven_contract_tests_when_reading_readme(self) -> None:
        assert_that(_mentions_consumer_driven_contracts(_read_readme())).is_false()

    def test_should_not_claim_consumer_driven_contract_tests_when_reading_design_doc(self) -> None:
        assert_that(_mentions_consumer_driven_contracts(_read_design_doc())).is_false()

    def test_should_not_claim_consumer_driven_contract_tests_when_reading_cli_doc(self) -> None:
        assert_that(_mentions_consumer_driven_contracts(_read_cli_doc())).is_false()


class TestContributingDescribesTheProtectedMainAndReleases:
    @pytest.mark.parametrize("phrase", CONTRIBUTING_REQUIRED_PHRASES)
    def test_should_describe_the_gate_settings_and_release_steps_when_reading_contributing(self, phrase: str) -> None:
        assert_that(CONTRIBUTING_PATH.read_text(encoding="utf-8")).contains(phrase)

    @pytest.mark.parametrize("phrase", CONTRIBUTING_RETIRED_PHRASES)
    def test_should_not_describe_the_retired_check_or_release_steps_when_reading_contributing(
        self, phrase: str
    ) -> None:
        assert_that(CONTRIBUTING_PATH.read_text(encoding="utf-8")).does_not_contain(phrase)


class TestChangelogPointsToTheGitHubReleases:
    def test_should_not_keep_the_stub_entry_when_reading_the_changelog(self) -> None:
        assert_that(CHANGELOG_PATH.read_text(encoding="utf-8")).does_not_contain(CHANGELOG_RETIRED_PHRASE)

    def test_should_point_to_the_github_releases_when_reading_the_changelog(self) -> None:
        assert_that(CHANGELOG_PATH.read_text(encoding="utf-8")).contains("GitHub releases")


class TestReadmeNamesTheCorrelationHeader:
    def test_should_name_the_header_the_middleware_reads_when_reading_readme(self) -> None:
        assert_that(_read_readme()).contains(f"`{CORRELATION_HEADER}`")


class TestCliDocStatesTheConfigRule:
    def test_should_name_the_default_config_of_every_command_that_reads_one_when_reading_cli_doc(self) -> None:
        assert_that(_documented_default_configs()).is_equal_to(_declared_default_configs())

    def test_should_list_every_config_backed_flag_with_its_field_kind_and_commands_when_reading_cli_doc(
        self,
    ) -> None:
        assert_that(_documented_config_bindings()).is_equal_to(_declared_config_bindings())

    def test_should_list_only_declared_flags_the_config_does_not_set_when_reading_cli_doc(self) -> None:
        assert_that(_documented_unbacked_flag_statuses()).is_equal_to({PLAIN_FLAG})

    def test_should_tell_a_config_backed_flag_from_a_plain_one_when_checking_eval_flags(self) -> None:
        eval_args_type = load_command("eval")[1]

        statuses = [_flag_status(eval_args_type, flag) for flag in ("--dataset", "--k-neighbors", "--no-such-flag")]

        assert_that(statuses).is_equal_to([CONFIG_BACKED_FLAG, PLAIN_FLAG, UNDECLARED_FLAG])

    def test_should_name_the_commands_that_take_each_authored_corpus_flag_when_reading_cli_doc(self) -> None:
        assert_that(_documented_corpus_flag_commands()).is_equal_to(_declared_corpus_flag_commands())

    def test_should_quote_the_help_text_of_a_config_backed_flag_when_reading_cli_doc(self) -> None:
        assert_that(_read_cli_doc()).contains(f"`{FROM_CONFIG_HELP}`")


class TestCliDocStatesTheDistanceVocabulary:
    def test_should_list_the_distance_vocabulary_in_order_when_reading_cli_doc(self) -> None:
        assert_that(_documented_distance_names()).is_equal_to(list(get_args(DistanceMetric)))

    def test_should_not_say_eval_skips_tfidf_retrieval_when_reading_cli_doc(self) -> None:
        assert_that(_normalised(_read_cli_doc())).does_not_contain(RETIRED_RETRIEVAL_SKIP_CLAIM)


class TestDesignDocNamesTheSharedCliHelpers:
    def test_should_name_every_cli_module_that_is_not_a_command_when_reading_design_doc(self) -> None:
        assert_that(_cli_helper_modules_missing_from_design_doc()).is_empty()

    def test_should_find_the_flag_resolver_and_the_dispatcher_when_listing_cli_helper_modules(self) -> None:
        assert_that(_cli_helper_module_stems()).contains("flag_resolution", "main")
