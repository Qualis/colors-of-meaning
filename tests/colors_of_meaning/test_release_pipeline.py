import copy
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Set, Tuple

import pytest
import yaml  # type: ignore
from assertpy import assert_that
from hypothesis import assume, given, settings
from hypothesis import strategies as st

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_DIRECTORY = REPOSITORY_ROOT / ".github" / "settings"
MAIN_RULESET_PATH = SETTINGS_DIRECTORY / "ruleset-main.json"
TAG_RULESET_PATH = SETTINGS_DIRECTORY / "ruleset-tags.json"
WORKFLOW_PERMISSIONS_PATH = SETTINGS_DIRECTORY / "actions-workflow-permissions.json"
WORKFLOWS_DIRECTORY = REPOSITORY_ROOT / ".github" / "workflows"
GATE_WORKFLOW_PATH = WORKFLOWS_DIRECTORY / "pr-gate.yml"
SERVICE_WORKFLOW_PATH = WORKFLOWS_DIRECTORY / "service.yml"
GITHUB_SETTINGS_SCRIPT = REPOSITORY_ROOT / "bin" / "github-settings"
RELEASE_CHANNEL_SCRIPT = REPOSITORY_ROOT / "bin" / "release-channel"
GIT_ARCHIVAL_PATH = REPOSITORY_ROOT / ".git_archival.txt"
GIT_ATTRIBUTES_PATH = REPOSITORY_ROOT / ".gitattributes"
SOURCE_MANIFEST_PATH = REPOSITORY_ROOT / "MANIFEST.in"
STABLE_ARCHIVAL_TEMPLATE = [
    "node: $Format:%H$",
    "node-date: $Format:%cI$",
    "describe-name: $Format:%(describe:tags=true,match=*[0-9]*)$",
]
ARCHIVAL_SUBSTITUTION = [".git_archival.txt", "export-subst"]
ARCHIVAL_FILES_KEPT_OUT_OF_THE_SDIST = {"exclude .git_archival.txt", "exclude .gitattributes"}
SMOKE_WITH_THE_BUILD_VERSION = './bin/smoke-service "$SERVICE_IMAGE" "$VERSION"'
BUILD_VERSION = "${{ steps.docker-build.outputs.VERSION }}"

GATE_JOB = "gate"
GATE_STEP_IDS = ("ansible-lint", "shellcheck", "tox")
CHECK_NAME_CHANGING_KEYS = {"name", "strategy"}
CHECK_SKIPPING_KEYS = {"if", "continue-on-error"}
TRIGGER_NARROWING_KEYS = {"paths", "paths-ignore", "branches-ignore"}
EVERY_PULL_REQUEST_UPDATE = {"opened", "synchronize", "reopened"}
GITHUB_ACTIONS_APP_ID = 15368
UNMEETABLE_RULE_TYPES = {"required_linear_history", "required_signatures", "merge_queue"}
REQUIRED_RULE_PARAMETERS = {
    "pull_request": {
        "dismiss_stale_reviews_on_push",
        "require_code_owner_review",
        "require_last_push_approval",
        "required_approving_review_count",
        "required_review_thread_resolution",
    },
    "required_status_checks": {"strict_required_status_checks_policy", "required_status_checks"},
}
TAG_RULE_TYPES = {"creation", "update", "deletion", "non_fast_forward"}
ORGANIZATION_ADMIN_BYPASS = [{"actor_id": 1, "actor_type": "OrganizationAdmin", "bypass_mode": "always"}]
TOOLCHAIN_WORKFLOWS = ("builder.yml", "development.yml")
MAIN_BRANCH_ONLY = "github.ref == 'refs/heads/main'"
WRITE_PERMISSION_EXCEPTIONS = {"service.yml:release"}
PULL_REQUEST_CONCURRENCY_GROUP = "pr-gate-${{ github.event.pull_request.number }}"
TIME_LIMITS_IN_MINUTES = {
    "builder.yml:matrix": 30,
    "builder.yml:latest": 10,
    "development.yml:matrix": 30,
    "development.yml:latest": 10,
    "pr-gate.yml:gate": 20,
    "service.yml:test": 30,
    "service.yml:build": 45,
    "service.yml:service-manifests": 10,
    "service.yml:release": 10,
}
TEST_JOB_STEP_IDS = ["checkout", "first-parent-check", "free-disk-space", "docker-login", "test", "pytest-upload"]
BUILD_JOB_STEP_IDS = [
    "checkout",
    "free-disk-space",
    "docker-login",
    "docker-build",
    "channel",
    "image-smoke",
    "dist-upload",
    "image-push",
]
FULL_HISTORY_JOBS = ("test", "build")
ON_A_TAG = "startsWith(github.ref, 'refs/tags/')"
FIRST_PARENT_CHECK = (
    'commit=$(git rev-parse "${GITHUB_SHA}^{commit}")\n'
    'git rev-list --first-parent origin/main | grep -Fx "$commit" >/dev/null'
)
CHANNEL_COMMAND = (
    "git for-each-ref --format='%(refname:short) %(objecttype)' 'refs/tags/v*'"
    ' | ./bin/release-channel "$GITHUB_EVENT_NAME" "$GITHUB_REF" "$GITHUB_RUN_ATTEMPT" "$VERSION"'
    ' >> "$GITHUB_OUTPUT"'
)
PUBLISHING_CHANNELS = 'contains(fromJSON(\'["main","release","prerelease"]\'), steps.channel.outputs.CHANNEL)'
MANIFEST_JOB_CONDITION = (
    'github.run_attempt == 1 && contains(fromJSON(\'["main","release","prerelease"]\'), needs.build.outputs.CHANNEL)'
)
MANIFEST_COMMAND = './create-latest.sh service "$VERSION" "$MOVING_TAG"'
RELEASE_JOB_CONDITION = 'contains(fromJSON(\'["release","prerelease"]\'), needs.build.outputs.CHANNEL)'
DIST_UPLOAD_CONDITION = (
    "matrix.configuration.platform == 'amd64'"
    ' && contains(fromJSON(\'["release","prerelease"]\'), steps.channel.outputs.CHANNEL)'
)
RELEASE_CREATION = (
    'gh release create "$GITHUB_REF_NAME" --repo "$GITHUB_REPOSITORY" --verify-tag --generate-notes'
    ' --title "$GITHUB_REF_NAME" "$release_kind" dist/*.whl dist/*.tar.gz'
)
RELEASE_ASSETS = "dist/*.whl\ndist/*.tar.gz"
RELEASED_TAG = "v0.1.0"
RELEASED_DISTRIBUTIONS = ("colors_of_meaning-0.1.0-py3-none-any.whl", "colors_of_meaning-0.1.0.tar.gz")
RELEASE_KINDS = [
    pytest.param("prerelease", "", "--prerelease", id="pre-release"),
    pytest.param("release", "latest", "--latest=true", id="release-moving-latest"),
    pytest.param("release", "", "--latest=false", id="release-below-a-higher-one"),
]
DEVELOPMENT_VERSION = "0.1.0.post1.dev3.g1a2b3c4"
PIPE_FLOODING_LINES = 100_000
RELEASE_NUMBERS = st.integers(min_value=0, max_value=999)
RELEASE_CANDIDATE_NUMBERS = st.one_of(st.none(), st.integers(min_value=1, max_value=99))
RELEASE_NUMBER_TRIPLES = st.tuples(RELEASE_NUMBERS, RELEASE_NUMBERS, RELEASE_NUMBERS)
VERSION_SUFFIXES = st.sampled_from(["", "rc1", "rc2", ".post1", ".dev1", ".post1.dev3.g1a2b3c4"])
READ_ONLY_WORKFLOW_PERMISSIONS = {"default_workflow_permissions": "read", "can_approve_pull_request_reviews": False}

TEST_REPOSITORY = "example/settings-under-test"
REPOSITORY_ARGUMENTS = ("--repo", TEST_REPOSITORY)
MAIN_RULESET_ID = 11
TAG_RULESET_ID = 12
RULESETS_ENDPOINT = f"repos/{TEST_REPOSITORY}/rulesets"
WORKFLOW_PERMISSIONS_ENDPOINT = f"repos/{TEST_REPOSITORY}/actions/permissions/workflow"
REPOSITORY_VIEW_FIXTURE = "repo_view"
GH_CREDENTIAL_VARIABLES = {"GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GH_HOST", "GH_REPO"}
RECORDING_GH = r"""#!/usr/bin/env bash
printf '%s\n' "$*" >> "$GH_CALLS"
if [ -n "${GH_FAILS_ON:-}" ] && [[ "$*" == *"$GH_FAILS_ON"* ]]; then
  exit 1
fi
if [ "$1" = "repo" ]; then
  cat "$GH_FIXTURES/repo_view"
elif [ "$1" = "api" ] && [ "$#" -eq 2 ]; then
  endpoint=${2%%\?*}
  cat "$GH_FIXTURES/${endpoint//\//_}"
fi
"""


@dataclass(frozen=True)
class GitHubSettingsRun:
    exit_status: int
    calls: List[str]
    output: str


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _main_ruleset() -> Dict[str, Any]:
    return _read_json(MAIN_RULESET_PATH)


def _tag_ruleset() -> Dict[str, Any]:
    return _read_json(TAG_RULESET_PATH)


def _rule(ruleset: Dict[str, Any], rule_type: str) -> Dict[str, Any]:
    return next(rule for rule in ruleset["rules"] if rule["type"] == rule_type)


def _rule_parameters(ruleset: Dict[str, Any], rule_type: str) -> Dict[str, Any]:
    return _rule(ruleset, rule_type)["parameters"]


def _required_status_checks() -> List[Dict[str, Any]]:
    return _rule_parameters(_main_ruleset(), "required_status_checks")["required_status_checks"]


def _read_gate_workflow() -> Dict[Any, Any]:
    return yaml.safe_load(GATE_WORKFLOW_PATH.read_text(encoding="utf-8"))


def _workflow_triggers(workflow: Dict[Any, Any]) -> Dict[str, Any]:
    return workflow.get("on", workflow.get(True, {}))


def _read_workflows() -> Dict[str, Dict[Any, Any]]:
    paths = sorted(WORKFLOWS_DIRECTORY.glob("*.yml"))
    return {path.name: yaml.safe_load(path.read_text(encoding="utf-8")) for path in paths}


def _workflow_jobs() -> Dict[str, Dict[str, Any]]:
    workflows = _read_workflows()
    return {f"{name}:{job_id}": job for name, workflow in workflows.items() for job_id, job in workflow["jobs"].items()}


def _grants_write(permissions: Any) -> bool:
    return permissions == "write-all" or (isinstance(permissions, dict) and "write" in permissions.values())


def _workflows_without_read_only_permissions() -> List[str]:
    workflows = _read_workflows()
    return [
        name
        for name, workflow in workflows.items()
        if not workflow.get("permissions") or _grants_write(workflow["permissions"])
    ]


def _jobs_granted_write() -> List[str]:
    return [job_name for job_name, job in _workflow_jobs().items() if _grants_write(job.get("permissions"))]


def _jobs_without_time_limit() -> List[str]:
    return [job_name for job_name, job in _workflow_jobs().items() if "timeout-minutes" not in job]


def _time_limits() -> Dict[str, Any]:
    return {job_name: job.get("timeout-minutes") for job_name, job in _workflow_jobs().items()}


def _toolchain_workflow(name: str) -> Dict[Any, Any]:
    return _read_workflows()[name]


def _toolchain_push_step(name: str) -> Dict[str, Any]:
    steps = _toolchain_workflow(name)["jobs"]["matrix"]["steps"]
    return next(step for step in steps if step.get("id") == "docker-push")


@dataclass(frozen=True)
class ChannelCase:
    event: str
    ref: str
    attempt: str
    version: str
    tags: str = ""


@dataclass(frozen=True)
class ChannelRun:
    exit_status: int
    output: str
    reason: str


def _decision(channel: str, moving_tag: str = "") -> Tuple[int, str]:
    return (0, f"CHANNEL={channel}\nMOVING_TAG={moving_tag}\n")


REFUSED = (1, "")
PUBLISHING_NOTHING = _decision("none")
NEVER_PUBLISHING_CASES = [
    pytest.param(ChannelCase("schedule", "refs/heads/main", "1", DEVELOPMENT_VERSION), id="row-1-schedule"),
    pytest.param(
        ChannelCase("workflow_dispatch", "refs/tags/v0.1.0", "1", "0.1.0", "v0.1.0 tag"), id="row-1-manual-run-on-a-tag"
    ),
    pytest.param(ChannelCase("push", "refs/tags/v0.1.0", "2", "0.1.0", "v0.1.0 tag"), id="row-2-re-run-of-a-tag"),
    pytest.param(ChannelCase("push", "refs/heads/main", "2", DEVELOPMENT_VERSION), id="row-2-re-run-on-main"),
    pytest.param(ChannelCase("push", "refs/heads/main", "1", "0.1.0"), id="row-4-main-at-a-release"),
    pytest.param(ChannelCase("push", "refs/heads/feature", "1", DEVELOPMENT_VERSION), id="row-5-another-branch"),
]
PUBLISHING_CASES = [
    pytest.param(
        ChannelCase("push", "refs/heads/main", "1", DEVELOPMENT_VERSION), _decision("main", "main"), id="row-3-main"
    ),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.1.0-rc.1", "1", "0.1.0rc1", "v0.1.0-rc.1 tag"),
        _decision("prerelease"),
        id="row-10-pre-release",
    ),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.2.0-rc.1", "1", "0.2.0rc1", "v0.1.0 tag\nv0.2.0-rc.1 tag"),
        _decision("prerelease"),
        id="row-10-pre-release-of-the-next-version",
    ),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.1.0", "1", "0.1.0", "v0.1.0-rc.1 tag\nv0.1.0 tag"),
        _decision("release", "latest"),
        id="row-11-first-release",
    ),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.10.0", "1", "0.10.0", "v0.9.0 tag\nv0.10.0 tag"),
        _decision("release", "latest"),
        id="row-11-numeric-order",
    ),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.1.0", "1", "0.1.0", "v0.1.0 tag\nv0.2.0-rc.1 tag"),
        _decision("release", "latest"),
        id="row-11-above-a-newer-pre-release",
    ),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.1.1", "1", "0.1.1", "v0.1.1 tag\nv0.2.0 tag"),
        _decision("release"),
        id="row-12-below-a-newer-release",
    ),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.1.0", "1", "0.1.0", "v0.1.0 tag\nv9 tag"),
        _decision("release", "latest"),
        id="stray-malformed-higher-tag",
    ),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.1.0", "1", "0.1.0", "v0.1.0 tag\nv9.0.0 commit"),
        _decision("release", "latest"),
        id="stray-lightweight-higher-tag",
    ),
]
DECIDED_WITHOUT_THE_TAGS_CASES = [
    pytest.param(never_publishing.values[0], PUBLISHING_NOTHING, id=never_publishing.id)
    for never_publishing in NEVER_PUBLISHING_CASES
] + PUBLISHING_CASES[:1]
REFUSED_CASES = [
    pytest.param(ChannelCase("push", f"refs/tags/{tag}", "1", "0.1.0", f"{tag} tag"), id=f"row-6-{tag}")
    for tag in ("v0.1", "v01.0.0", "0.1.0", "v0.1.0-rc.0", "v0.1.0-beta.1")
] + [
    pytest.param(ChannelCase("push", "refs/tags/v0.1.0", "1", "0.1.1", "v0.1.0 tag"), id="row-7-another-version"),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.1.0-rc.1", "1", "0.1.0", "v0.1.0-rc.1 tag"), id="row-7-the-final-version"
    ),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.1.0", "1", DEVELOPMENT_VERSION, "v0.1.0 tag"),
        id="row-7-a-development-version",
    ),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.1.0-rc.1", "1", "0.1.0rc2", "v0.1.0-rc.1 tag"),
        id="row-7-another-release-candidate",
    ),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.1.0", "1", "0.1.0rc1", "v0.1.0 tag"), id="row-7-a-pre-release-version"
    ),
    pytest.param(ChannelCase("push", "refs/tags/v0.1.0", "1", "0.1.0", "v0.1.0 commit"), id="row-8-lightweight-tag"),
    pytest.param(ChannelCase("push", "refs/tags/v0.1.0", "1", "0.1.0", "v0.0.9 tag"), id="row-8-absent-tag"),
    pytest.param(
        ChannelCase("push", "refs/tags/v0.1.0-rc.2", "1", "0.1.0rc2", "v0.1.0 tag\nv0.1.0-rc.2 tag"),
        id="row-9-pre-release-after-its-release",
    ),
]


def _run_release_channel(case: ChannelCase) -> ChannelRun:
    completed = subprocess.run(
        [str(RELEASE_CHANNEL_SCRIPT), case.event, case.ref, case.attempt, case.version],
        input=case.tags,
        check=False,
        capture_output=True,
        text=True,
    )
    return ChannelRun(completed.returncode, completed.stdout, completed.stderr)


def _channel_outcome(case: ChannelCase) -> Tuple[int, str]:
    run = _run_release_channel(case)
    return (run.exit_status, run.output)


def _channel_outcome_through_a_flooded_pipe(case: ChannelCase, scratch: Path) -> Tuple[int, str]:
    flood = scratch / "tags"
    flood.write_text("".join(f"v0.0.{patch} tag\n" for patch in range(PIPE_FLOODING_LINES)), encoding="utf-8")
    completed = subprocess.run(
        ["bash", "-o", "pipefail", "-c", 'cat "$1" | "${@:2}"', "flood", str(flood), str(RELEASE_CHANNEL_SCRIPT)]
        + [case.event, case.ref, case.attempt, case.version],
        check=False,
        capture_output=True,
        text=True,
    )
    return (completed.returncode, completed.stdout)


def _release(major: int, minor: int, patch: int, candidate: Any) -> Tuple[str, str]:
    suffix_of_tag = f"-rc.{candidate}" if candidate else ""
    suffix_of_version = f"rc{candidate}" if candidate else ""
    return (f"v{major}.{minor}.{patch}{suffix_of_tag}", f"{major}.{minor}.{patch}{suffix_of_version}")


def _version(major: int, minor: int, patch: int, suffix: str) -> str:
    return f"{major}.{minor}.{patch}{suffix}"


RELEASES = st.builds(_release, RELEASE_NUMBERS, RELEASE_NUMBERS, RELEASE_NUMBERS, RELEASE_CANDIDATE_NUMBERS)
VERSIONS = st.builds(_version, RELEASE_NUMBERS, RELEASE_NUMBERS, RELEASE_NUMBERS, VERSION_SUFFIXES)


def _tag_push(tag: str, version: str) -> ChannelCase:
    return ChannelCase("push", f"refs/tags/{tag}", "1", version, f"{tag} tag")


def _service_workflow() -> Dict[Any, Any]:
    return yaml.safe_load(SERVICE_WORKFLOW_PATH.read_text(encoding="utf-8"))


def _service_job(name: str) -> Dict[str, Any]:
    return _service_workflow()["jobs"][name]


def _step_ids(job_name: str) -> List[str]:
    return [step["id"] for step in _service_job(job_name)["steps"]]


def _service_step(job_name: str, step_id: str) -> Dict[str, Any]:
    return next(step for step in _service_job(job_name)["steps"] if step["id"] == step_id)


def _run_script(step: Dict[str, Any]) -> str:
    return step["run"].strip()


def _release_creation(release_kind: str) -> str:
    return (
        f"release create {RELEASED_TAG} --repo {TEST_REPOSITORY} --verify-tag --generate-notes"
        f" --title {RELEASED_TAG} {release_kind} dist/{RELEASED_DISTRIBUTIONS[0]} dist/{RELEASED_DISTRIBUTIONS[1]}"
    )


def _run_release_step(scratch: Path, channel: str, moving_tag: str) -> List[str]:
    environment = _isolated_gh_environment(scratch, "")
    environment.update(
        CHANNEL=channel, MOVING_TAG=moving_tag, GITHUB_REF_NAME=RELEASED_TAG, GITHUB_REPOSITORY=TEST_REPOSITORY
    )
    (scratch / "dist").mkdir()
    for distribution in RELEASED_DISTRIBUTIONS:
        (scratch / "dist" / distribution).write_text("", encoding="utf-8")
    release_script = _run_script(_service_step("release", "github-release"))
    subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", release_script],
        env=environment,
        cwd=scratch,
        check=False,
        capture_output=True,
        text=True,
    )
    return _recorded_calls(scratch)


def _gate_job() -> Dict[str, Any]:
    return _read_gate_workflow()["jobs"][GATE_JOB]


def _gate_steps_that_can_be_skipped() -> List[str]:
    steps = [step for step in _gate_job()["steps"] if step.get("id") in GATE_STEP_IDS]
    return [step["id"] for step in steps if CHECK_SKIPPING_KEYS & set(step)]


def _gate_pull_request_trigger() -> Dict[str, Any]:
    return _workflow_triggers(_read_gate_workflow())["pull_request"]


def _rules_missing_required_parameters() -> List[str]:
    rules = [rule for ruleset in (_main_ruleset(), _tag_ruleset()) for rule in ruleset["rules"]]
    return [rule["type"] for rule in rules if _missing_parameters(rule)]


def _missing_parameters(rule: Dict[str, Any]) -> Set[str]:
    return REQUIRED_RULE_PARAMETERS.get(rule["type"], set()) - set(rule.get("parameters", {}))


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _write_fixtures(fixture_directory: Path, fixtures: Dict[str, Any]) -> None:
    fixture_directory.mkdir()
    for endpoint, answer in fixtures.items():
        text = answer if isinstance(answer, str) else json.dumps(answer)
        (fixture_directory / endpoint.replace("/", "_")).write_text(text, encoding="utf-8")


def _isolated_gh_environment(scratch: Path, failing_call: str) -> Dict[str, str]:
    stub_directory = scratch / "stubs"
    stub_directory.mkdir()
    _write_executable(stub_directory / "gh", RECORDING_GH)
    (scratch / "gh-config").mkdir()
    environment = {key: value for key, value in os.environ.items() if key not in GH_CREDENTIAL_VARIABLES}
    environment.update(
        PATH=f"{stub_directory}{os.pathsep}{os.environ['PATH']}",
        GH_CONFIG_DIR=str(scratch / "gh-config"),
        GH_CALLS=str(scratch / "gh-calls"),
        GH_FIXTURES=str(scratch / "fixtures"),
        GH_FAILS_ON=failing_call,
    )
    return environment


def _recorded_calls(scratch: Path) -> List[str]:
    calls_path = scratch / "gh-calls"
    return calls_path.read_text(encoding="utf-8").splitlines() if calls_path.exists() else []


def _run_github_settings(
    scratch: Path, arguments: Tuple[str, ...], fixtures: Dict[str, Any], failing_call: str = ""
) -> GitHubSettingsRun:
    environment = _isolated_gh_environment(scratch, failing_call)
    _write_fixtures(scratch / "fixtures", fixtures)
    completed = subprocess.run(
        [str(GITHUB_SETTINGS_SCRIPT), *arguments],
        env=environment,
        cwd=scratch,
        check=False,
        capture_output=True,
        text=True,
    )
    return GitHubSettingsRun(completed.returncode, _recorded_calls(scratch), completed.stdout + completed.stderr)


def _with_api_additions(pull_request_rule: Dict[str, Any]) -> None:
    pull_request_rule["parameters"].update(required_reviewers=[], require_extra_approval_for_unattributed_changes=False)


def _live_ruleset(committed: Dict[str, Any], ruleset_id: int) -> Dict[str, Any]:
    live = copy.deepcopy(committed)
    live.update(
        id=ruleset_id,
        source=TEST_REPOSITORY,
        source_type="Repository",
        created_at="2027-01-02T00:00:00Z",
        current_user_can_bypass="never",
        _links={"self": {"href": f"https://api.example/{RULESETS_ENDPOINT}/{ruleset_id}"}},
    )
    live["rules"] = list(reversed(live["rules"]))
    for actor in live["bypass_actors"]:
        actor["actor_id"] = None
    return live


def _summary(ruleset: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("id", "name", "target", "enforcement", "source", "source_type", "_links", "created_at")
    return {key: ruleset[key] for key in keys}


def _matching_repository() -> Dict[str, Any]:
    main_ruleset = _live_ruleset(_main_ruleset(), MAIN_RULESET_ID)
    _with_api_additions(_rule(main_ruleset, "pull_request"))
    tag_ruleset = _live_ruleset(_tag_ruleset(), TAG_RULESET_ID)
    return {
        RULESETS_ENDPOINT: [_summary(main_ruleset), _summary(tag_ruleset)],
        f"{RULESETS_ENDPOINT}/{MAIN_RULESET_ID}": main_ruleset,
        f"{RULESETS_ENDPOINT}/{TAG_RULESET_ID}": tag_ruleset,
        WORKFLOW_PERMISSIONS_ENDPOINT: _read_json(WORKFLOW_PERMISSIONS_PATH),
        REPOSITORY_VIEW_FIXTURE: TEST_REPOSITORY,
    }


def _empty_repository() -> Dict[str, Any]:
    return {RULESETS_ENDPOINT: [], WORKFLOW_PERMISSIONS_ENDPOINT: {}}


def _live_main_ruleset(repository: Dict[str, Any]) -> Dict[str, Any]:
    return repository[f"{RULESETS_ENDPOINT}/{MAIN_RULESET_ID}"]


def _allow_rebase_merges(repository: Dict[str, Any]) -> None:
    _rule_parameters(_live_main_ruleset(repository), "pull_request")["allowed_merge_methods"].append("rebase")


def _require_linear_history(repository: Dict[str, Any]) -> None:
    _live_main_ruleset(repository)["rules"].append({"type": "required_linear_history"})


def _drop_deletion_rule(repository: Dict[str, Any]) -> None:
    ruleset = _live_main_ruleset(repository)
    ruleset["rules"] = [rule for rule in ruleset["rules"] if rule["type"] != "deletion"]


def _add_team_bypass(repository: Dict[str, Any]) -> None:
    _live_main_ruleset(repository)["bypass_actors"].append(
        {"actor_id": 5, "actor_type": "Team", "bypass_mode": "always"}
    )


def _delete_main_ruleset(repository: Dict[str, Any]) -> None:
    repository[RULESETS_ENDPOINT] = [
        summary for summary in repository[RULESETS_ENDPOINT] if summary["id"] != MAIN_RULESET_ID
    ]


def _add_uncommitted_ruleset(repository: Dict[str, Any]) -> None:
    repository[RULESETS_ENDPOINT].append(
        {"id": 99, "name": "made by hand", "target": "branch", "enforcement": "active", "source_type": "Repository"}
    )


def _grant_write_token(repository: Dict[str, Any]) -> None:
    repository[WORKFLOW_PERMISSIONS_ENDPOINT]["default_workflow_permissions"] = "write"


def _disable_main_ruleset(repository: Dict[str, Any]) -> None:
    _live_main_ruleset(repository)["enforcement"] = "disabled"


def _narrow_main_ruleset_conditions(repository: Dict[str, Any]) -> None:
    _live_main_ruleset(repository)["conditions"]["ref_name"]["include"] = ["refs/heads/release"]


def _retarget_main_ruleset(repository: Dict[str, Any]) -> None:
    _live_main_ruleset(repository)["target"] = "tag"


def _add_organization_ruleset_named_like_the_main_ruleset(repository: Dict[str, Any]) -> None:
    repository[RULESETS_ENDPOINT].append(
        {
            "id": 98,
            "name": _main_ruleset()["name"],
            "target": "branch",
            "enforcement": "active",
            "source": "example",
            "source_type": "Organization",
        }
    )


def _add_ruleset_named_like_the_permissions_file(repository: Dict[str, Any]) -> None:
    repository[RULESETS_ENDPOINT].append(
        {
            "id": 97,
            "name": WORKFLOW_PERMISSIONS_PATH.stem,
            "target": "branch",
            "enforcement": "active",
            "source_type": "Repository",
        }
    )


def _drifted_repository(drift: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
    repository = _matching_repository()
    drift(repository)
    return repository


def _calls_with_method(calls: List[str], method: str) -> List[str]:
    return [call for call in calls if f" -X {method} " in f" {call} "]


def _calls_other_than_plain_reads(calls: List[str]) -> List[str]:
    return [call for call in calls if call.split()[0] != "api" or len(call.split()) != 2]


def _endpoint(call: str) -> str:
    words = call.split()
    return words[3] if words[1] == "-X" else words[1]


def _endpoints_outside(calls: List[str], repository: str) -> List[str]:
    endpoints = [_endpoint(call) for call in calls if call.startswith("api ")]
    return [endpoint for endpoint in endpoints if not endpoint.startswith(f"repos/{repository}/")]


def _settings_file_upload(method: str, endpoint: str, settings_file: Path) -> str:
    return f"api -X {method} {endpoint} --input {settings_file}"


class TestMainRulesetRequiresTheGate:
    def test_should_require_the_gate_workflow_job_ids_when_reading_the_main_ruleset(self) -> None:
        contexts = [check["context"] for check in _required_status_checks()]

        assert_that(contexts).is_equal_to(list(_read_gate_workflow()["jobs"]))

    def test_should_pin_every_required_check_to_github_actions_when_reading_the_main_ruleset(self) -> None:
        sources = {check["integration_id"] for check in _required_status_checks()}

        assert_that(sources).is_equal_to({GITHUB_ACTIONS_APP_ID})

    def test_should_keep_the_gate_check_named_after_its_job_when_reading_the_gate_workflow(self) -> None:
        assert_that(CHECK_NAME_CHANGING_KEYS & set(_gate_job())).is_empty()

    def test_should_never_skip_the_gate_job_when_reading_the_gate_workflow(self) -> None:
        assert_that(CHECK_SKIPPING_KEYS & set(_gate_job())).is_empty()

    def test_should_never_skip_a_gate_step_when_reading_the_gate_workflow(self) -> None:
        assert_that(_gate_steps_that_can_be_skipped()).is_empty()

    def test_should_run_every_gate_step_when_reading_the_gate_workflow(self) -> None:
        step_ids = [step.get("id") for step in _gate_job()["steps"]]

        assert_that(step_ids).contains(*GATE_STEP_IDS)

    def test_should_run_the_gate_on_every_pull_request_to_main_when_reading_its_trigger(self) -> None:
        trigger = _gate_pull_request_trigger()

        assert_that(trigger["branches"]).is_equal_to(["main"])
        assert_that(TRIGGER_NARROWING_KEYS & set(trigger)).is_empty()

    def test_should_report_the_gate_for_every_pull_request_update_when_reading_its_trigger(self) -> None:
        types = set(_gate_pull_request_trigger().get("types", EVERY_PULL_REQUEST_UPDATE))

        assert_that(EVERY_PULL_REQUEST_UPDATE - types).is_empty()

    def test_should_require_an_up_to_date_branch_when_reading_the_main_ruleset(self) -> None:
        parameters = _rule_parameters(_main_ruleset(), "required_status_checks")

        assert_that(parameters["strict_required_status_checks_policy"]).is_true()

    def test_should_require_no_approval_when_reading_the_main_ruleset(self) -> None:
        parameters = _rule_parameters(_main_ruleset(), "pull_request")

        assert_that(parameters["required_approving_review_count"]).is_equal_to(0)

    def test_should_allow_only_merge_commits_and_squashes_when_reading_the_main_ruleset(self) -> None:
        parameters = _rule_parameters(_main_ruleset(), "pull_request")

        assert_that(parameters["allowed_merge_methods"]).is_equal_to(["merge", "squash"])

    def test_should_let_nobody_bypass_the_main_ruleset_when_reading_it(self) -> None:
        assert_that(_main_ruleset()["bypass_actors"]).is_empty()

    def test_should_protect_the_default_branch_when_reading_the_main_ruleset(self) -> None:
        assert_that(_main_ruleset()["conditions"]["ref_name"]["include"]).is_equal_to(["~DEFAULT_BRANCH"])

    def test_should_block_deletion_and_force_pushes_when_reading_the_main_ruleset(self) -> None:
        rule_types = {rule["type"] for rule in _main_ruleset()["rules"]}

        assert_that(rule_types).contains("deletion", "non_fast_forward")

    def test_should_carry_no_rule_the_project_cannot_meet_when_reading_the_main_ruleset(self) -> None:
        rule_types = {rule["type"] for rule in _main_ruleset()["rules"]}

        assert_that(rule_types & UNMEETABLE_RULE_TYPES).is_empty()

    def test_should_enforce_both_rulesets_when_reading_them(self) -> None:
        enforcement = {_main_ruleset()["enforcement"], _tag_ruleset()["enforcement"]}

        assert_that(enforcement).is_equal_to({"active"})

    def test_should_give_every_rule_the_parameters_the_api_requires_when_reading_both_rulesets(self) -> None:
        assert_that(_rules_missing_required_parameters()).is_empty()


class TestTagRulesetKeepsTagsToAdmins:
    def test_should_target_every_tag_when_reading_the_tag_ruleset(self) -> None:
        ruleset = _tag_ruleset()

        assert_that((ruleset["target"], ruleset["conditions"]["ref_name"]["include"])).is_equal_to(("tag", ["~ALL"]))

    def test_should_restrict_creating_moving_and_deleting_tags_when_reading_the_tag_ruleset(self) -> None:
        rule_types = {rule["type"] for rule in _tag_ruleset()["rules"]}

        assert_that(rule_types).is_equal_to(TAG_RULE_TYPES)

    def test_should_let_only_organization_admins_bypass_when_reading_the_tag_ruleset(self) -> None:
        assert_that(_tag_ruleset()["bypass_actors"]).is_equal_to(ORGANIZATION_ADMIN_BYPASS)

    def test_should_write_the_tag_rules_without_parameters_when_reading_the_tag_ruleset(self) -> None:
        rules_with_parameters = [rule["type"] for rule in _tag_ruleset()["rules"] if "parameters" in rule]

        assert_that(rules_with_parameters).is_empty()

    def test_should_require_no_status_check_on_tags_when_reading_the_tag_ruleset(self) -> None:
        rule_types = {rule["type"] for rule in _tag_ruleset()["rules"]}

        assert_that(rule_types).does_not_contain("required_status_checks")


class TestWorkflowPermissionsAreReadOnly:
    def test_should_keep_the_default_token_read_only_when_reading_the_permissions_file(self) -> None:
        assert_that(_read_json(WORKFLOW_PERMISSIONS_PATH)).is_equal_to(READ_ONLY_WORKFLOW_PERMISSIONS)


class TestWorkflowsHaveLeastPrivilegeAndTimeLimits:
    def test_should_declare_read_only_permissions_at_the_top_when_reading_every_workflow(self) -> None:
        assert_that(_workflows_without_read_only_permissions()).is_empty()

    def test_should_grant_write_only_to_the_release_job_when_reading_every_workflow(self) -> None:
        assert_that(set(_jobs_granted_write()) - WRITE_PERMISSION_EXCEPTIONS).is_empty()

    def test_should_give_every_job_a_time_limit_when_reading_every_workflow(self) -> None:
        assert_that(_jobs_without_time_limit()).is_empty()

    def test_should_use_the_specified_time_limits_when_reading_every_workflow(self) -> None:
        assert_that(_time_limits()).is_equal_to(TIME_LIMITS_IN_MINUTES)

    def test_should_key_the_gate_concurrency_on_the_pull_request_when_reading_the_gate_workflow(self) -> None:
        assert_that(_read_gate_workflow()["concurrency"]["group"]).is_equal_to(PULL_REQUEST_CONCURRENCY_GROUP)


class TestToolchainImagesPublishOnlyFromMain:
    @pytest.mark.parametrize("workflow_name", TOOLCHAIN_WORKFLOWS)
    def test_should_push_images_only_from_main_when_reading_a_toolchain_workflow(self, workflow_name: str) -> None:
        assert_that(_toolchain_push_step(workflow_name).get("if")).is_equal_to(MAIN_BRANCH_ONLY)

    @pytest.mark.parametrize("workflow_name", TOOLCHAIN_WORKFLOWS)
    def test_should_move_latest_only_from_main_when_reading_a_toolchain_workflow(self, workflow_name: str) -> None:
        assert_that(_toolchain_workflow(workflow_name)["jobs"]["latest"].get("if")).is_equal_to(MAIN_BRANCH_ONLY)


class TestReleaseChannelDecidesWhatARunPublishes:
    @pytest.mark.parametrize("case", NEVER_PUBLISHING_CASES)
    def test_should_publish_nothing_when_the_run_is_not_a_first_push_of_main_or_a_tag(self, case: ChannelCase) -> None:
        assert_that(_channel_outcome(case)).is_equal_to(PUBLISHING_NOTHING)

    @pytest.mark.parametrize("case, decision", PUBLISHING_CASES)
    def test_should_name_the_channel_and_moving_tag_when_the_run_publishes(
        self, case: ChannelCase, decision: Tuple[int, str]
    ) -> None:
        assert_that(_channel_outcome(case)).is_equal_to(decision)

    @pytest.mark.parametrize("case", REFUSED_CASES)
    def test_should_fail_without_a_decision_when_the_tag_cannot_be_released(self, case: ChannelCase) -> None:
        assert_that(_channel_outcome(case)).is_equal_to(REFUSED)

    def test_should_give_the_reason_when_refusing_a_tag(self) -> None:
        run = _run_release_channel(ChannelCase("push", "refs/tags/v0.1.0", "1", "0.1.1", "v0.1.0 tag"))

        assert_that(run.reason).contains("0.1.1", "v0.1.0")

    def test_should_give_the_reason_when_publishing(self) -> None:
        run = _run_release_channel(ChannelCase("push", "refs/heads/main", "1", DEVELOPMENT_VERSION))

        assert_that(run.reason).contains(DEVELOPMENT_VERSION)

    @pytest.mark.parametrize("case, decision", DECIDED_WITHOUT_THE_TAGS_CASES)
    def test_should_drain_its_input_when_it_decides_without_reading_the_tags(
        self, case: ChannelCase, decision: Tuple[int, str], tmp_path: Path
    ) -> None:
        assert_that(_channel_outcome_through_a_flooded_pipe(case, tmp_path)).is_equal_to(decision)

    @pytest.mark.parametrize("arguments", [(), ("push", "refs/heads/main", "1")])
    def test_should_exit_two_when_the_arguments_are_wrong(self, arguments: Tuple[str, ...]) -> None:
        completed = subprocess.run(
            [str(RELEASE_CHANNEL_SCRIPT), *arguments], input="", check=False, capture_output=True, text=True
        )

        assert_that((completed.returncode, completed.stdout)).is_equal_to((2, ""))

    def test_should_be_executable_when_reading_the_script(self) -> None:
        assert_that(os.access(RELEASE_CHANNEL_SCRIPT, os.X_OK)).is_true()

    @settings(max_examples=25)
    @given(release=RELEASES)
    def test_should_accept_the_version_of_any_valid_release_tag(self, release: Tuple[str, str]) -> None:
        tag, version = release

        assert_that(_run_release_channel(_tag_push(tag, version)).exit_status).is_equal_to(0)

    @settings(max_examples=25)
    @given(release=RELEASES, other_version=VERSIONS)
    def test_should_refuse_every_other_version_for_a_valid_release_tag(
        self, release: Tuple[str, str], other_version: str
    ) -> None:
        tag, version = release
        assume(other_version != version)

        assert_that(_run_release_channel(_tag_push(tag, other_version)).exit_status).is_equal_to(1)

    @settings(max_examples=25)
    @given(release_numbers=RELEASE_NUMBER_TRIPLES, candidate=RELEASE_CANDIDATE_NUMBERS, suffix=VERSION_SUFFIXES)
    def test_should_refuse_every_other_version_of_the_same_release_for_a_valid_release_tag(
        self, release_numbers: Tuple[int, int, int], candidate: Any, suffix: str
    ) -> None:
        tag, version = _release(*release_numbers, candidate)
        other_version = _version(*release_numbers, suffix)
        assume(other_version != version)

        assert_that(_run_release_channel(_tag_push(tag, other_version)).exit_status).is_equal_to(1)


class TestServiceWorkflowReleasesFromTags:
    def test_should_run_on_release_tags_when_reading_the_service_trigger(self) -> None:
        assert_that(_workflow_triggers(_service_workflow())["push"]["tags"]).is_equal_to(["v*"])

    def test_should_build_only_after_the_tests_pass_when_reading_the_service_workflow(self) -> None:
        assert_that(_service_job("build")["needs"]).is_equal_to("test")

    def test_should_run_the_test_script_in_the_test_job_when_reading_the_service_workflow(self) -> None:
        assert_that(_run_script(_service_step("test", "test"))).is_equal_to("./test.sh")

    def test_should_check_the_tag_and_then_test_in_order_when_reading_the_test_job(self) -> None:
        assert_that(_step_ids("test")).is_equal_to(TEST_JOB_STEP_IDS)

    def test_should_decide_smoke_and_upload_before_any_push_when_reading_the_build_job(self) -> None:
        assert_that(_step_ids("build")).is_equal_to(BUILD_JOB_STEP_IDS)

    @pytest.mark.parametrize("job_name", FULL_HISTORY_JOBS)
    def test_should_fetch_the_full_history_when_checking_out(self, job_name: str) -> None:
        assert_that(_service_step(job_name, "checkout")["with"]["fetch-depth"]).is_equal_to(0)

    def test_should_check_the_first_parent_line_only_for_tags_when_reading_the_test_job(self) -> None:
        assert_that(_service_step("test", "first-parent-check")["if"]).is_equal_to(ON_A_TAG)

    def test_should_check_the_first_parent_line_without_an_early_exit_when_reading_the_test_job(self) -> None:
        assert_that(_run_script(_service_step("test", "first-parent-check"))).is_equal_to(FIRST_PARENT_CHECK)

    def test_should_decide_the_channel_with_the_release_channel_script_when_reading_the_build_job(self) -> None:
        assert_that(_run_script(_service_step("build", "channel"))).is_equal_to(CHANNEL_COMMAND)

    def test_should_push_images_only_for_a_publishing_channel_when_reading_the_build_job(self) -> None:
        assert_that(_service_step("build", "image-push")["if"]).is_equal_to(PUBLISHING_CHANNELS)

    def test_should_upload_the_distributions_only_for_a_release_when_reading_the_build_job(self) -> None:
        assert_that(_service_step("build", "dist-upload")["if"]).is_equal_to(DIST_UPLOAD_CONDITION)

    def test_should_fail_the_upload_when_a_distribution_is_missing_when_reading_the_build_job(self) -> None:
        upload = _service_step("build", "dist-upload")["with"]

        assert_that((upload["path"].strip(), upload["if-no-files-found"])).is_equal_to((RELEASE_ASSETS, "error"))

    def test_should_publish_manifest_lists_only_on_a_first_attempt_when_reading_the_manifest_job(self) -> None:
        assert_that(_service_job("service-manifests")["if"]).is_equal_to(MANIFEST_JOB_CONDITION)

    def test_should_pass_the_version_and_moving_tag_when_reading_the_manifest_job(self) -> None:
        assert_that(_run_script(_service_step("service-manifests", "docker-create-manifests"))).is_equal_to(
            MANIFEST_COMMAND
        )

    def test_should_release_only_releases_and_pre_releases_when_reading_the_release_job(self) -> None:
        assert_that(_service_job("release")["if"]).is_equal_to(RELEASE_JOB_CONDITION)

    def test_should_let_only_the_release_job_write_contents_when_reading_it(self) -> None:
        assert_that(_service_job("release")["permissions"]).is_equal_to({"contents": "write"})

    def test_should_download_the_distributions_into_dist_when_reading_the_release_job(self) -> None:
        assert_that(_service_step("release", "download-dist")["with"]).is_equal_to({"name": "dist", "path": "dist"})

    def test_should_create_the_release_only_from_an_existing_tag_when_reading_the_release_job(self) -> None:
        assert_that(_run_script(_service_step("release", "github-release"))).contains(RELEASE_CREATION)

    @pytest.mark.parametrize("channel, moving_tag, release_kind", RELEASE_KINDS)
    def test_should_mark_the_github_release_as_the_docker_tags_do_when_running_the_release_step(
        self, channel: str, moving_tag: str, release_kind: str, tmp_path: Path
    ) -> None:
        calls = _run_release_step(tmp_path, channel, moving_tag)

        assert_that(calls).is_equal_to([_release_creation(release_kind)])


class TestSourceArchivesCarryTheVersion:
    def test_should_hold_the_stable_archival_template_when_reading_the_archival_file(self) -> None:
        assert_that(GIT_ARCHIVAL_PATH.read_text(encoding="utf-8").splitlines()).is_equal_to(STABLE_ARCHIVAL_TEMPLATE)

    def test_should_expand_the_archival_template_in_archives_when_reading_the_git_attributes(self) -> None:
        attributes = [line.split() for line in GIT_ATTRIBUTES_PATH.read_text(encoding="utf-8").splitlines()]

        assert_that(attributes).contains(ARCHIVAL_SUBSTITUTION)

    def test_should_keep_the_archival_files_out_of_the_sdist_when_reading_the_source_manifest(self) -> None:
        lines = set(SOURCE_MANIFEST_PATH.read_text(encoding="utf-8").splitlines())

        assert_that(ARCHIVAL_FILES_KEPT_OUT_OF_THE_SDIST - lines).is_empty()


class TestImagesProveTheirVersionBeforeAPush:
    def test_should_smoke_test_each_image_against_the_build_version_when_reading_the_build_job(self) -> None:
        assert_that(_run_script(_service_step("build", "image-smoke"))).is_equal_to(SMOKE_WITH_THE_BUILD_VERSION)

    def test_should_give_the_smoke_test_the_build_version_when_reading_the_build_job(self) -> None:
        assert_that(_service_step("build", "image-smoke")["env"]["VERSION"]).is_equal_to(BUILD_VERSION)


class TestGitHubSettingsApply:
    def test_should_create_each_ruleset_when_the_repository_has_none(self, tmp_path: Path) -> None:
        run = _run_github_settings(tmp_path, ("apply", *REPOSITORY_ARGUMENTS), _empty_repository())

        assert_that(_calls_with_method(run.calls, "POST")).is_equal_to(
            [
                _settings_file_upload("POST", RULESETS_ENDPOINT, MAIN_RULESET_PATH),
                _settings_file_upload("POST", RULESETS_ENDPOINT, TAG_RULESET_PATH),
            ]
        )

    def test_should_update_each_ruleset_by_its_id_when_the_repository_has_it(self, tmp_path: Path) -> None:
        run = _run_github_settings(tmp_path, ("apply", *REPOSITORY_ARGUMENTS), _matching_repository())

        assert_that(_calls_with_method(run.calls, "PUT")[:2]).is_equal_to(
            [
                _settings_file_upload("PUT", f"{RULESETS_ENDPOINT}/{MAIN_RULESET_ID}", MAIN_RULESET_PATH),
                _settings_file_upload("PUT", f"{RULESETS_ENDPOINT}/{TAG_RULESET_ID}", TAG_RULESET_PATH),
            ]
        )

    def test_should_set_the_workflow_permissions_when_applying(self, tmp_path: Path) -> None:
        run = _run_github_settings(tmp_path, ("apply", *REPOSITORY_ARGUMENTS), _empty_repository())

        assert_that(run.calls).contains(
            _settings_file_upload("PUT", WORKFLOW_PERMISSIONS_ENDPOINT, WORKFLOW_PERMISSIONS_PATH)
        )

    def test_should_exit_zero_when_every_call_succeeds(self, tmp_path: Path) -> None:
        run = _run_github_settings(tmp_path, ("apply", *REPOSITORY_ARGUMENTS), _empty_repository())

        assert_that((run.exit_status, len(run.calls))).is_equal_to((0, 4))

    def test_should_stop_at_the_first_failed_call_when_applying(self, tmp_path: Path) -> None:
        run = _run_github_settings(
            tmp_path, ("apply", *REPOSITORY_ARGUMENTS), _empty_repository(), failing_call=MAIN_RULESET_PATH.name
        )

        assert_that(run.exit_status).is_not_equal_to(0)
        assert_that(run.calls[-1]).ends_with(MAIN_RULESET_PATH.name)

    def test_should_address_only_the_given_repository_when_applying(self, tmp_path: Path) -> None:
        run = _run_github_settings(tmp_path, ("apply", *REPOSITORY_ARGUMENTS), _matching_repository())

        assert_that((bool(run.calls), _endpoints_outside(run.calls, TEST_REPOSITORY))).is_equal_to((True, []))


class TestGitHubSettingsCheck:
    def test_should_make_only_read_calls_when_checking(self, tmp_path: Path) -> None:
        run = _run_github_settings(tmp_path, ("check", *REPOSITORY_ARGUMENTS), _matching_repository())

        assert_that((len(run.calls), _calls_other_than_plain_reads(run.calls))).is_equal_to((4, []))

    def test_should_exit_zero_when_the_repository_matches_the_committed_settings(self, tmp_path: Path) -> None:
        run = _run_github_settings(tmp_path, ("check", *REPOSITORY_ARGUMENTS), _matching_repository())

        assert_that((run.exit_status, bool(run.calls))).is_equal_to((0, True))

    @pytest.mark.parametrize(
        "drift",
        [
            _allow_rebase_merges,
            _require_linear_history,
            _drop_deletion_rule,
            _add_team_bypass,
            _delete_main_ruleset,
            _add_uncommitted_ruleset,
            _grant_write_token,
            _disable_main_ruleset,
            _narrow_main_ruleset_conditions,
            _retarget_main_ruleset,
            _add_organization_ruleset_named_like_the_main_ruleset,
            _add_ruleset_named_like_the_permissions_file,
        ],
    )
    def test_should_exit_one_when_the_repository_drifts_from_the_committed_settings(
        self, tmp_path: Path, drift: Callable[[Dict[str, Any]], None]
    ) -> None:
        run = _run_github_settings(tmp_path, ("check", *REPOSITORY_ARGUMENTS), _drifted_repository(drift))

        assert_that((run.exit_status, bool(run.calls))).is_equal_to((1, True))

    def test_should_name_the_drifted_setting_when_checking(self, tmp_path: Path) -> None:
        run = _run_github_settings(
            tmp_path, ("check", *REPOSITORY_ARGUMENTS), _drifted_repository(_allow_rebase_merges)
        )

        assert_that((bool(run.calls), "allowed_merge_methods" in run.output)).is_equal_to((True, True))

    def test_should_name_an_uncommitted_active_ruleset_when_checking(self, tmp_path: Path) -> None:
        run = _run_github_settings(
            tmp_path, ("check", *REPOSITORY_ARGUMENTS), _drifted_repository(_add_uncommitted_ruleset)
        )

        assert_that((bool(run.calls), "made by hand" in run.output)).is_equal_to((True, True))

    def test_should_name_the_owner_of_an_uncommitted_ruleset_when_it_shares_a_committed_name(
        self, tmp_path: Path
    ) -> None:
        run = _run_github_settings(
            tmp_path,
            ("check", *REPOSITORY_ARGUMENTS),
            _drifted_repository(_add_organization_ruleset_named_like_the_main_ruleset),
        )

        assert_that((bool(run.calls), "ruleset of the organization example" in run.output)).is_equal_to((True, True))

    def test_should_check_the_current_repository_when_no_repository_is_given(self, tmp_path: Path) -> None:
        run = _run_github_settings(tmp_path, ("check",), _matching_repository())

        assert_that((run.exit_status, run.calls[0])).is_equal_to(
            (0, "repo view --json nameWithOwner --jq .nameWithOwner")
        )


class TestGitHubSettingsArguments:
    @pytest.mark.parametrize(
        "arguments",
        [
            (),
            ("sync",),
            ("check", "--repo"),
            ("check", "--repository", TEST_REPOSITORY),
            ("check", "--repo", "no-owner"),
            ("check", "--repo", TEST_REPOSITORY, "extra"),
        ],
    )
    def test_should_exit_two_before_any_call_when_the_arguments_are_wrong(
        self, tmp_path: Path, arguments: Tuple[str, ...]
    ) -> None:
        run = _run_github_settings(tmp_path, arguments, _matching_repository())

        assert_that((run.exit_status, run.calls)).is_equal_to((2, []))

    def test_should_be_executable_when_reading_the_script(self) -> None:
        assert_that(os.access(GITHUB_SETTINGS_SCRIPT, os.X_OK)).is_true()
