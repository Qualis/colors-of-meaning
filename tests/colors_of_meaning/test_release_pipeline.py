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

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_DIRECTORY = REPOSITORY_ROOT / ".github" / "settings"
MAIN_RULESET_PATH = SETTINGS_DIRECTORY / "ruleset-main.json"
TAG_RULESET_PATH = SETTINGS_DIRECTORY / "ruleset-tags.json"
WORKFLOW_PERMISSIONS_PATH = SETTINGS_DIRECTORY / "actions-workflow-permissions.json"
WORKFLOWS_DIRECTORY = REPOSITORY_ROOT / ".github" / "workflows"
GATE_WORKFLOW_PATH = WORKFLOWS_DIRECTORY / "pr-gate.yml"
GITHUB_SETTINGS_SCRIPT = REPOSITORY_ROOT / "bin" / "github-settings"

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
    "update": {"update_allows_fetch_and_merge"},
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
    "service.yml:build": 45,
    "service.yml:service-latest": 10,
}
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
