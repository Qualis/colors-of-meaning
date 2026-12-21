from pathlib import Path

from assertpy import assert_that

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
README_PATH = REPOSITORY_ROOT / "README.MD"
DESIGN_DOC_PATH = REPOSITORY_ROOT / "docs" / "design.md"
CLI_DOC_PATH = REPOSITORY_ROOT / "docs" / "cli.md"
TOX_CONFIGURATION_PATH = REPOSITORY_ROOT / "tox.ini"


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


class TestDocsDiscloseTheEvaluationShortlist:
    def test_should_not_repeat_the_retired_compression_claims_when_reading_readme(self) -> None:
        assert_that(_retired_compression_claims_in(_read_readme())).is_empty()

    def test_should_not_claim_matched_bit_budgets_when_reading_design_doc(self) -> None:
        assert_that(_normalised(_read_design_doc())).does_not_contain("matched bit budgets")

    def test_should_mention_the_shortlist_when_reading_readme(self) -> None:
        assert_that(_normalised(_read_readme())).contains("shortlist")

    def test_should_mention_the_shortlist_when_reading_design_doc(self) -> None:
        assert_that(_normalised(_read_design_doc())).contains("shortlist")

    def test_should_mention_the_shortlist_when_reading_cli_doc(self) -> None:
        assert_that(_normalised(_read_cli_doc())).contains("shortlist")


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
