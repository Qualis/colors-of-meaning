# Plan: Protect main with the PR gate, and tag releases

## Implementation Strategy

The work goes from what GitHub enforces, to what CI publishes, to what the docs say:

1. The settings become JSON in `.github/settings/`, with `bin/github-settings` to apply and
   check them. A test ties the required check to the gate's real job id.
2. The disabled mock and documentation jobs, the files only they use, and the OpenAPI artifact
   only they read are removed (SPEC Decision 13), and `"$GITHUB_OUTPUT"` is quoted. This
   leaves nothing for the next commit's policy to exempt, and actionlint clean.
3. Every workflow declares read-only permissions and time limits. The gate's concurrency is
   keyed on the pull request, and the toolchain images publish only from `main`.
4. The service workflow gains a `test` job that every image push waits for, and the release
   channels:
   - `bin/release-channel` decides what a run publishes;
   - a tag build checks its commit is on `main`'s first-parent line;
   - `create-latest.sh` takes the moving tag;
   - a `release` job creates the GitHub release.

   The README's image paragraph changes in the same commit.
5. The API and source archives carry the package version.
6. `CONTRIBUTING.rst`, `CHANGELOG.rst` and the ROADMAP describe the protected `main` and the
   release process.

Each commit's new tests are written first, and each commit leaves `tox` green. Nothing in this
plan changes a GitHub setting, pushes a tag or runs a workflow. Those steps are the owner's,
after the merge (SPEC Decision 18). V7's dry runs also need the owner's approval.

Commits are built as tree snapshots, as in specs 047-050:
- each is gated with the CI toolchain (tox 4.71.1, tox-uv 1.40.1, uv 0.14.0, Python 3.11) and
  `shellcheck -x ./*.sh bin/*`, in a clean worktree without `artifacts/` or `documents/`;
- actionlint also runs from commit 2 on;
- the final tree also passes `bin/test` in the arm64 builder image (`--pull never`);
- nothing is committed until the owner has seen every tree.

The gate scripts are copies of spec 050's, in `/tmp/claude-1000/s/357483404498/scratchpad/spec051/`.

## Layer Changes

### Domain, Application, Infrastructure and Shared Layers

None.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `api/main.py:51`: `APPLICATION_VERSION = __version__`, imported from `colors_of_meaning`.

### Outside `src/`

See SPEC "Outside `src/`".

## Dependency Injection

None.

## Commits

| # | Message |
|---|---|
| 1 | `ci(settings): keep the main and tag rulesets and the token defaults as code` (also adds this SPEC.md and PLAN.md) |
| 2 | `chore(ci): remove the disabled mock and documentation image jobs and the artifact only they read` |
| 3 | `ci: declare read-only permissions and time limits, and publish toolchain images only from main` |
| 4 | `feat(release): test before any push, and publish versioned images and a GitHub release from a release tag` |
| 5 | `fix(version): report the package version in the API and in source archives, and check it before any push` |
| 6 | `docs: describe the protected main and the release process` |

No commit carries a Co-Authored-By trailer.

Two changes from the task list below were made during implementation:
- The smoke test's version check (`bin/smoke-service IMAGE [VERSION]`, the workflow passing
  `$VERSION`, its pin and the README lines) is in commit 5, not commit 4. Until commit 5 the
  API reports the hard-coded `1.0.0`, so commit 4's workflow would have failed its own smoke
  step.
- The new service workflow pins are in `test_release_pipeline.py`, beside the workflow policy
  tests, not in `test_docs_claims_consistency.py`. That file keeps its existing service workflow
  and `create-latest.sh` tests, rewritten as task 4 says, and gains the README, CONTRIBUTING
  and CHANGELOG guards.

## Task List

Line numbers are at 64ab354. The YAML and JSON files carry no comments. The only exception is
the existing `# vX.Y.Z` tag after each pinned action, which is kept and copied for any reused
action.

1. [ ] **The settings as code** (commit 1)
   - Add the three files under `.github/settings/`, exactly as SPEC gives them.
   - Add `bin/github-settings` (bash, `set -euo pipefail`, executable):
     - **Arguments:** `apply` or `check`, then an optional `--repo OWNER/NAME`. Anything else
       prints the usage and exits 2. It finds the settings directory from its own path, so it
       runs from any directory.
     - **`apply`:** for each `ruleset-*.json`, read its `name` with `python3 -I`, then list
       `repos/$repo/rulesets?per_page=100` and pick the id with that name. Then run
       `gh api -X PUT "repos/$repo/rulesets/$id" --input FILE` or
       `gh api -X POST "repos/$repo/rulesets" --input FILE`. Then
       `gh api -X PUT "repos/$repo/actions/permissions/workflow" --input …`. A failed call stops
       the script.
     - **`check`:** `GET` the list, each committed ruleset by id, and
       `actions/permissions/workflow`, then compare them in one embedded `python3 -I` program.
       - The program only canonicalises each side and compares the canonical JSON: a recursive
         subset of the committed keys; rules sorted by `type`; required checks by `context`;
         lists of scalars sorted; `actor_id` dropped for `OrganizationAdmin`.
       - It also lists active rulesets from the list endpoint whose name is not committed and
         whose target is `branch` or `tag`.
       - It prints one line per difference and exits 1 on any.
       - It stays small enough to read at a glance, about 30 lines. Its behaviour is covered by
         the subprocess tests below, because no linter, type checker or coverage run reaches
         code inside a bash string. Putting it in a `.py` file under `bin/` would break the
         shellcheck gate.
     - It never reads or prints a token.
   - Add `tests/colors_of_meaning/test_release_pipeline.py`:
     - **The ruleset and the gate** (SPEC "The required check matches the gate"):
       - the required contexts equal the gate workflow's job ids;
       - the `gate` job has no `name`, `strategy`, `if` or `continue-on-error`;
       - the ansible-lint, shellcheck and tox steps have no `if` or `continue-on-error`;
       - the `pull_request` trigger has the branch `main`, no path or branch-ignore filter, and
         no `types`, or types that cover opened, synchronize and reopened;
       - `integration_id` is 15368, approvals are 0, strict mode is on, and there is no bypass;
       - the merge methods are merge and squash;
       - there is no `required_linear_history`, `required_signatures` or `merge_queue` rule.
     - **Required parameters:** a table holds the REST schema's required parameters per rule
       type (`pull_request` five, `required_status_checks` two, `update` one). Each rule in both
       files that has `parameters` carries them.
     - **The tag ruleset:** target `tag`, include `~ALL`, the four rules, and the one admin
       bypass.
     - **The permissions file** equals
       `{"default_workflow_permissions": "read", "can_approve_pull_request_reviews": false}`.
     - **The script,** run by path (not through `bash`) so that a missing executable bit fails
       the test, through a recording `gh`:
       - The stub appends its arguments to `$GH_CALLS`. It answers a `gh api` GET (no `-X`
         other than GET, and no `--input`) from `$GH_FIXTURES/<endpoint with / as _>`, and
         answers `repo view` from a fixture. It fails any call whose arguments contain
         `$GH_FAILS_ON`. Matching on a substring means the tests never have to rebuild the
         exact `--input` path the script forms.
       - Every test builds its environment from `os.environ` minus `GH_TOKEN`, `GITHUB_TOKEN`,
         `GH_ENTERPRISE_TOKEN`, `GH_HOST` and `GH_REPO`. It sets `GH_CONFIG_DIR` to an empty
         `tmp_path` directory, runs with `cwd=tmp_path`, and passes
         `--repo example/settings-under-test`, except in the one `repo view` test.
       - The tests pin:
         - `apply` posts a ruleset whose name is absent, and puts one whose name is present,
           by its id;
         - `apply` sends each file with `--input`;
         - `apply` stops at the first failed call and exits non-zero;
         - every call goes to `repos/example/settings-under-test/…`;
         - `check` makes only `GET` calls;
         - `check` exits 0 on a matching repository whose fixtures reorder the rules and carry
           keys the API adds, at the top level (`id`, `source`, `source_type`, `_links`,
           `created_at`, `current_user_can_bypass`) and nested (`required_reviewers` and
           `require_extra_approval_for_unattributed_changes` in the pull request rule's
           parameters);
         - `check` exits 1 on each of these: a changed rule parameter, an extra rule, a
           missing rule, a changed bypass actor, a missing ruleset, an extra active ruleset,
           and write permissions;
         - a bad argument exits 2, before any `gh` call;
         - every test that reaches a `gh` call also checks that the stub recorded it;
         - `bin/github-settings` is executable (`os.access(path, os.X_OK)`).
   - Keep each test grade A, with filters in helpers (the xenon lesson), and keep each test to
     at most two checks.

2. [ ] **Remove the disabled jobs** (commit 2; the owner confirmed on 2027-01-01)
   - `service.yml:142-end`: remove `mock-matrix`, `mock`, `documentation-matrix` and
     `documentation`.
   - `service.yml:88-101`: remove the `stage-openapi` and `upload-openapi-artifact` steps. Their
     artifact was downloaded only by the removed jobs, and the file they copy is written only by
     a test, which leaves the build job in commit 4.
   - `service.yml:86`: quote `"$GITHUB_OUTPUT"` (SC2086).
   - Copy the pinned `actions/download-artifact` line (`:169`, `# v8.0.2`) into the scratchpad.
     Commit 4's `release` job reuses it.
   - Delete `build-using-version.sh`, `bin/create-image-using-version`,
     `infrastructure/packer/mock.pkr.hcl` and `infrastructure/packer/documentation.pkr.hcl`.
   - First grep the whole tree, including `infrastructure/ansible` and the docs, for each name.
     Nothing else references them today.

3. [ ] **Permissions, time limits and guards** (commit 3)
   - `pr-gate.yml`: concurrency group `pr-gate-${{ github.event.pull_request.number }}`
     (`:11-13`); `timeout-minutes: 20` on `gate`.
   - `service.yml`: top-level `permissions: contents: read`; `timeout-minutes` 45 on `build`
     and 10 on `service-latest` (renamed in commit 4).
   - `builder.yml` and `development.yml`:
     - top-level `permissions: contents: read`;
     - `timeout-minutes` 30 on `matrix` and 10 on `latest`;
     - `if: github.ref == 'refs/heads/main'` on the `docker-push` step (`:47-50`) and on the
       `latest` job (`:52-54`).
   - `test_release_pipeline.py`, a workflow policy over every file in `.github/workflows/`:
     - each workflow declares top-level `permissions` with no `write`;
     - each job has `timeout-minutes`;
     - no job but the service `release` job asks for a `write` permission;
     - the gate's concurrency group names the pull request number;
     - the builder and development `docker-push` step and `latest` job carry the `main` guard.

4. [ ] **The test job and the release channels** (commit 4)
   - **`bin/release-channel EVENT REF ATTEMPT VERSION`** (bash, executable):
     - Its first statement reads all of stdin (`tags=$(cat)`), before any decision or exit.
       It then keeps as existing tags only the lines that match the format with object type
       `tag`.
     - It prints `CHANNEL=…` and `MOVING_TAG=…` on stdout, and one reason line on stderr.
     - Row 8 looks for the pushed tag among the stdin lines with object type `tag`.
     - It uses no early-exit pipeline, such as `sort -V | head`, under `pipefail`.
     - It implements SPEC's ordered table. The tag pattern is
       `^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-rc\.[1-9][0-9]*)?$`. The expected
       version is the tag without the leading `v`, with `-rc.` replaced by `rc`.
     - "Not below any existing `vA.B.C`" compares the three numbers as integers, with bash
       arithmetic or `sort -V` over the final tags only.
   - **`create-latest.sh`** (`:1-29`): `version=${2:-}` and `moving_tag=${3:-}`. With a
     version, it publishes the version's list, then the moving tag's list if one is given.
     Without a version, it is unchanged.
   - **`service.yml`:**
     - `on.push` gains `tags: ["v*"]` (`:5-7`).
     - Concurrency group
       `build-service-${{ github.ref }}-${{ github.event_name }}-${{ github.run_attempt }}`
       (`:11-13`).
     - A new **`test`** job on `ubuntu-latest`, with `timeout-minutes: 30`:
       1. checkout with `fetch-depth: 0`;
       2. a `first-parent-check` step, with `if: startsWith(github.ref, 'refs/tags/')`, that
          runs
          `commit=$(git rev-parse "${GITHUB_SHA}^{commit}")`, then
          `git rev-list --first-parent origin/main | grep -Fx "$commit" >/dev/null`. It must not
          use `grep -q` (SPEC: SIGPIPE under `pipefail`);
       3. the Free Disk Space step, copied from `build` (`:35-56`);
       4. Docker login;
       5. `./test.sh`;
       6. the pytest upload with `if: always()`.

       The `test` step and the `pytest-upload` step move here from `build` (`:65-78`), losing
       their amd64 conditions.
     - **`build`:**
       - gains `needs: test`, and its checkout sets `fetch-depth: 0` (`:31-33`);
       - the Docker:Build step quotes `"$GITHUB_OUTPUT"` (`:86`);
       - the step order becomes: `docker-build`, `channel`, `image-smoke`, `dist-upload`, then
         `image-push`;
       - `image-smoke` runs `./bin/smoke-service "$SERVICE_IMAGE" "$VERSION"`;
       - a `channel` step after `docker-build`, with `shell: bash` (pipefail), runs
         `git for-each-ref --format='%(refname:short) %(objecttype)' 'refs/tags/v*' | ./bin/release-channel "$GITHUB_EVENT_NAME" "$GITHUB_REF" "$GITHUB_RUN_ATTEMPT" "$VERSION" >> "$GITHUB_OUTPUT"`,
         with `VERSION` from `env:` (no `${{ }}` inside `run:`);
       - the job's outputs gain `CHANNEL` and `MOVING_TAG`;
       - `image-push` (`:112-117`) runs when
         `contains(fromJSON('["main","release","prerelease"]'), steps.channel.outputs.CHANNEL)`;
       - a `dist-upload` step on amd64, for `release` or `prerelease`, uploads `dist/*.whl` and
         `dist/*.tar.gz` as `dist`, with `if-no-files-found: error` and the pinned
         upload-artifact.
     - **`service-latest`** (`:119-140`) becomes **`service-manifests`**:
       - `if: github.run_attempt == 1 && contains(fromJSON('["main","release","prerelease"]'), needs.build.outputs.CHANNEL)`;
       - it runs `./create-latest.sh service "$VERSION" "$MOVING_TAG"` from `env:`;
       - `timeout-minutes: 10`.
     - A new **`release`** job:
       - `needs: [build, service-manifests]`;
       - `if: contains(fromJSON('["release","prerelease"]'), needs.build.outputs.CHANNEL)`;
       - `permissions: contents: write`, `timeout-minutes: 10`;
       - it downloads `dist` with `path: dist`, using the download-artifact pin that commit 2
         saved from 64ab354's `service.yml:169`;
       - it runs `ls dist/*.whl dist/*.tar.gz`, so a missing asset fails with a plain message;
       - then it runs `gh release create "$GITHUB_REF_NAME" --repo "$GITHUB_REPOSITORY"
         --verify-tag --generate-notes --title "$GITHUB_REF_NAME"`, plus `--prerelease`, or
         `--latest=true` or `--latest=false`, with `dist/*.whl dist/*.tar.gz` attached and
         `GH_TOKEN: ${{ github.token }}`.
   - **`bin/smoke-service IMAGE [VERSION]`:** with a version, a `version_probe` (like the
     existing probes, through `docker exec … python3 -c`) reads `/openapi.json`. The script
     fails unless `info.version`, with `+` replaced by `.`, equals `VERSION`. It adds the
     version to its success line. Without a version, it behaves as today, for local use. No
     test runs `bin/smoke-service` today, so V7's run is its check; a pin in
     `test_docs_claims_consistency.py` checks that the workflow passes the version.
   - **`README.MD` "### Service image"** (`:528-535`): the channel table and its consequences,
     and that the image is the release artifact (SPEC "Docs tell the truth"). It keeps
     `/health/live` and `./bin/smoke-service`, and names no Terraform.
   - **`test_release_pipeline.py`:** `bin/release-channel`, run by path:
     - one parametrized test per row of SPEC's table pins `CHANNEL` and `MOVING_TAG`, with the
       stdin each row needs;
     - the exit-1 rows, with malformed tags `v0.1`, `v01.0.0`, `0.1.0`, `v0.1.0-rc.0` and
       `v0.1.0-beta.1`, a lightweight tag, a mismatched version, and an rc after its final;
     - a stray higher tag, malformed (`v9`) or lightweight (`v9.0.0 commit`), changes no
       decision;
     - rows 1-5 exit 0 when 100,000 stdin lines are piped in under `bash -o pipefail`;
     - `bin/release-channel` is executable;
     - Hypothesis, with small `max_examples` because each example starts a process: for
       generated valid tags, given on stdin as annotated, the tag's own version is accepted,
       and any other generated version, drawn from a version-shaped strategy and filtered with
       `assume`, exits 1.
   - **`test_docs_claims_consistency.py`:**
     - `_service_workflow_job` (`:218`) indexes `["jobs"][name]`, so a renamed job raises;
     - retire `MAIN_BRANCH_ONLY` (`:193`), `CREATE_LATEST_FROM_BUILD_VERSION` (`:194`),
       `_service_latest_run_commands` (`:230`) and the tests at `:614` and `:617`;
     - `:620` pins the new `SERIALISED_SERVICE_RUNS` group;
     - `:625` checks `service-manifests` and `release` for no `continue-on-error`;
     - the `create-latest.sh` tests at `:642`, `:654` and `:679` pass a moving tag
       (`service 1.2.3 latest`, plus `service 1.2.3 main` as a second case);
     - `:664` is renamed, and `:667-677` keep their meaning with a moving tag;
     - a new case checks that a version with no moving tag publishes the version only;
     - the docker-stub helper sets `DOCKER_CONFIG` to an empty `tmp_path` directory, and the
       rewritten tests check that the stub recorded calls;
     - new pins cover:
       - the tag trigger;
       - `build.needs` holding `test`;
       - the `test` job running `./test.sh`;
       - `fetch-depth: 0` on the `test` and `build` checkouts;
       - the first-parent step, only on tags and before Docker login, with its exact
         pipefail-safe command;
       - the smoke step passing the version, and the step order ending in `image-push`;
       - the channel step's command;
       - the positive push condition;
       - the manifest job's condition and command;
       - the release job's permission, condition, `--verify-tag` and download `path`;
       - the `dist` upload's `if-no-files-found: error`;
     - the README's service-image section names `latest` only for releases.

5. [ ] **The version** (commit 5)
   - `api/main.py:51`: `APPLICATION_VERSION = __version__`.
   - `test_main_app.py:335`: compare `app.version` with
     `importlib.metadata.version("colors-of-meaning")`.
   - Add `.git_archival.txt` with the three template lines from setuptools_scm's docs (checked
     with context7 on 2027-01-01), and `.gitattributes` with `.git_archival.txt  export-subst`.
   - `MANIFEST.in` gains `exclude .git_archival.txt` and `exclude .gitattributes`.
   - `pyproject.toml` `[tool.mutmut] also_copy` (`:142-155`) gains `.git_archival.txt`,
     `.gitattributes` and `MANIFEST.in`, so the tests that read them pass in mutmut's copy.
   - `test_release_pipeline.py`: checks the three lines, the attribute and the two excludes. V4
     checks that they work.

6. [ ] **The docs** (commit 6)
   - `CONTRIBUTING.rst:142-169` and `CHANGELOG.rst:1-8`, as SPEC says.
   - `.specs/ROADMAP.md`: the `051` entry, in the style of `050`'s.
   - `pyproject.toml` `also_copy` gains `CONTRIBUTING.rst` and `CHANGELOG.rst`.
   - `test_docs_claims_consistency.py`:
     - required phrases in `CONTRIBUTING.rst`: ``` ``gate`` ```, `bin/github-settings apply`,
       `bin/github-settings check` and `disabled`;
     - retired phrases in `CONTRIBUTING.rst`: ``` ``pr-gate`` ```, `git push upstream` and
       `--repository pypi`;
     - the retired phrase `Initial project structure` in `CHANGELOG.rst`.
   - SPEC's "Verification of the implementation" section, written last.

## Acceptance Criteria Coverage

| SPEC section | Tasks |
|---|---|
| Main changes only through a green gate | 1 |
| The settings live in the repository | 1 |
| Release tags are protected | 1, 6 |
| Every image push waits for the tests | 4 |
| A tag publishes a release | 4 |
| Main builds publish development versions | 4 |
| Every workflow has least privilege and a time limit | 3, 4 |
| Builder and development images publish only from main | 3, rollout |
| The disabled image jobs go | 2 |
| The gate cannot cancel itself across forks | 3 |
| Versions reach the API and source archives | 5 |
| Docs tell the truth | 4 (README), 6 |
| Gate | every commit |

## Testing Strategy

- **Shell scripts are tested by running them by path**, with recording stubs for `gh` and
  `docker` first on `PATH`, as the existing `create-latest.sh` tests do. The `gh` stub tests
  run isolated from the developer's logged-in `gh` (task 1). No test reaches GitHub or Docker
  Hub.
- **`bin/release-channel` is a pure function of its arguments and stdin**, so its tests need no
  git repository and no stub.
- **Workflows are tested by parsing them** with `yaml.safe_load`, as the service workflow tests
  already are. YAML reads the `on:` key as `True`, and the helpers read both.
- **Each test has at most two checks**, all inside the test function, and each name starts with
  `test_should_`.
- **Verification steps:**
  - **V1.** `gate.sh` and actionlint on every commit tree.
  - **V2.** `bin/test` in the arm64 builder image, on the final tree.
  - **V3.** In a scratch clone of the final tree, the SPEC's V3 sequence with the real
    setuptools_scm and `git for-each-ref`. Record every decision.
  - **V4.** `git archive v0.1.0` of that scratch clone, extracted to a directory without
    `.git`, then `uv build`: the wheel and sdist are `0.1.0`. Also a `tox -e build` on the
    final tree: no archival warning in its log, and neither file in its sdist
    (`tar tzf dist/*.tar.gz`).
  - **V5.** `uvx --from actionlint-py actionlint .github/workflows/*.yml` on commit trees 2-6.
  - **V6.** `bin/github-settings` against the recording `gh`, with fixtures that change between
    runs as the API would: `apply` twice, then `check`. Then the same environment with no stub
    on `PATH`: the real `gh` exits with "not logged in" and no request is made.
  - **V7.** With the owner's approval, manual runs of Build Service and Build Builder on this
    branch. Both build and neither publishes. The service run's log shows the `test` job first,
    the channel `none`, and a version carrying the full history's commit count.
  - **V8.** After the merge, SPEC Decision 18, each step with the owner's approval.

## Observability Plan

- `bin/release-channel`'s reason line is the run log's record of why a run did or did not
  publish.
- `bin/github-settings check` prints each difference, so drift is visible without reading JSON.

## Risks and Mitigations

- **A required check that never reports blocks every pull request**, Dependabot's included.
  The test ties the ruleset to the gate's job ids, trigger and conditions, and the break-glass
  path and rename order are documented.
- **The ruleset is live as soon as it is applied, with no rehearsal mode on this plan.**
  - Apply it with no pull request open (there is none today).
  - Read it back with `check` and `GET rules/branches/main`.
  - Open the next pull request knowing it is the first test.
- **A release that fails part-way.**
  - No image is pushed on a re-run, so a tag whose build failed after any push is never
    re-pushed; the next number is released instead.
  - A failed `release` job is recovered with "Re-run failed jobs".
  - gh deletes its own draft when an upload fails. A draft survives only a killed job. It does
    not block a re-run, and the owner deletes it to avoid clutter.
- **The matrix job's outputs come from whichever leg finishes last.** Both legs compute the same
  version and channel from the same commit and tags. A dirty tree would break that, and the tag
  build would then fail its version check.
- **The first tag must sit on a commit that contains this workflow.** Tags are pushed one at a
  time, and each tag's run finishes before the next is pushed, because a run reads the tag list
  when it checks out, minutes after the push. Two runs that overlap could both decide that they
  are the newest.
- **`gh release create` with `GITHUB_TOKEN`.** GitHub documents a refusal when a release's
  target commit changes workflows relative to the default branch. With an existing tag, gh sends
  no `target_commitish`, so the caveat should not apply. The rc on `main`'s head cannot test it.
  If a future tag sits behind a workflow-changing `main`, expect a possible 403 or 404, and
  create the release by hand from the run's `dist` artifact.
- **Strict mode and Dependabot.** Each merge leaves the other open pull requests behind. The fix
  is "Update branch", or `@dependabot rebase` on Dependabot's own pull requests.
- **A longer service run.** The `test` job now runs before the builds instead of alongside the
  arm64 build, which adds about 4 minutes. The builds still run in parallel after it.
